# InferRef 0.14 Specification — MLX Affine 4-bit/8-bit Quantization, MLX Frontend & Evaluation MCP Parity

- **Status**: Draft Specification (Target Release: `0.14.0`)
- **Baseline**: InferRef `0.13.2` (`FORMAT_VERSION = "0.1"`, `QUANTIZED_FORMAT_VERSION = "1.0"`, `TESTCASE_FORMAT_VERSION = "0.2"`, `QUANTIZED_TESTCASE_VERSION = "0.4"`, `PACKED_TENSOR_FORMAT_VERSION = 2`)
- **Primary Motivation**: Enable end-to-end reference verification for inference engines (such as **Aila**) adopting **MLX affine 4-bit / 8-bit** quantization (`w = q * scale + bias`, unsigned packed codes, float `scales` & `biases`), while adding a lightweight, torch-free `inferref[mlx]` frontend and closing the `0.13` `evaluation_mcp.py` tool-parity gap.

---

## 1. Design Principles & Hard Invariants

1. **Core Stays Pure NumPy + Header-Only C++**:
   - `inferref` core (`ir`, `tensor`, `quantization`, `contracts`, `testcase`, `alignment`, `cli`, `agent`) MUST remain zero-torch and zero-mlx. Reading, validating, importing, and dequantizing MLX affine artifacts MUST work on Windows, Linux, and macOS with only `numpy>=1.24`.
2. **Wire Backward Compatibility**:
   - Do **not** bump `FORMAT_VERSION`, `QUANTIZED_FORMAT_VERSION`, `QUANTIZED_TESTCASE_VERSION`, or `PACKED_TENSOR_FORMAT_VERSION`.
   - Reuse already-frozen wire dtypes: `uint4` (wire code `19`, packed 2-per-byte in `PACKED_TENSOR_FORMAT_VERSION = 2`) and `uint8` (wire code `10`).
   - Do **not** break any existing `0.13.x` JSON/binary artifacts, `QuantizationSpec` round-trips, or C++ `quantization.hpp` consumers.
3. **Fail-Closed Validation Everywhere**:
   - Unknown quantization modes, unsupported bit widths (e.g., 2/3/6-bit in MLX importer), missing `biases`, `bias_value_id` combined with `zero_point_value_id`, or non-divisible/invalid group shapes MUST raise `QuantizationError` explicitly—never silently fall back to `bias = 0` or raw integer tensors.
4. **Cross-Platform MLX Packaging & Runtime Reality (Windows / Linux / macOS)**:
   - Official PyPI distributions for `mlx` (`0.33.0`) and `mlx-cpu` (`0.32.5+`) now ship provenance-attested **Windows (`win_amd64` / `win_arm64`)** wheels alongside macOS Apple Silicon and Linux (Python `>= 3.11`), and `mlx-lm` is a pure-Python (`py3-none-any`) wheel exposing a `[cpu]` extra (`mlx-lm[cpu]`).
   - However, on non-macOS platforms `mlx` is a thin binding package that requires an explicit backend extra (`mlx[cpu]` or `mlx[cuda12]`/`mlx[cuda13]`), and macOS-only Metal helpers (e.g., wired memory limits) must not be assumed on CPU devices.
   - Therefore:
     - **M1 & M2 (Core ABI, C++, Importer, Contracts)** run 100% natively on Windows/Linux/macOS with zero MLX dependency.
     - **M3 (`inferref[mlx]`)** uses platform-aware extras (`mlx[cpu]` on Windows/Linux, `mlx` on macOS) and targets device-agnostic `mlx.core` / `mlx.nn` APIs (CPU, Metal, CUDA). Unit tests MUST include both a deterministic fake-MLX suite (runs without `mlx` installed) and a `@pytest.mark.mlx` integration suite that runs natively on Windows (`mlx[cpu]`), Linux, or macOS whenever real `mlx` is installed.
5. **Blind-Oracle Security in `evaluation_mcp.py` (M4)**:
   - Adding alignment and patch-verification tools to `evaluation_mcp.py` MUST strictly preserve host-side oracle isolation: opaque URIs only, zero leakage of reference tensor payloads or hidden test inputs, and full audit logging + `sanitize_evaluation_response`.

---

## 2. Scope Overview (Milestones M1–M4)

| Milestone | Scope | Runtime Dependency | Primary Files |
|---|---|---|---|
| **M1** | MLX Affine `QuantizationSpec`, Python Reference, Built-in Contracts, Capability Tokens & C++ `quantization.hpp` Parity | Core (`numpy` only) + C++17 header | `inferref/quantization/spec.py`, `reference.py`, `artifacts.py`, `inferref/contracts/builtin.py`, `cpp/include/inferref/quantization.hpp` |
| **M2** | Offline MLX Affine 4-bit / 8-bit Importer (`safetensors` / weight dict -> `v0.4` `TestCase`) | Core (`numpy` only; optional `safetensors` for `.safetensors` path) | `inferref/quantization/importers/mlx.py`, `inferref/quantization/importers/__init__.py`, `inferref/quantization/__init__.py` |
| **M3** | Optional `inferref[mlx]` Module/Region Frontend (`TracePackage` + `mlx-lm` helper + `inferref doctor`) | Optional extra `mlx` (no `torch`) | `pyproject.toml`, `inferref/frontend/mlx/*`, `inferref/doctor.py`, `inferref/cli/` |
| **M4** | `evaluation_mcp.py` Tool Parity (`inferref_alignment_*` + `inferref_verify_patch` under blind-oracle sandbox) | Optional extra `agent` | `inferref/agent/evaluation.py`, `inferref/agent/evaluation_mcp.py` |

---

## 3. Detailed Technical Specification

### M1: MLX Affine Quantization ABI, Reference Math, Contracts & C++ Parity

#### 3.1 Mathematical Definition
MLX affine quantization stores unsigned integer codes $q \in [0, 2^b - 1]$ ($b \in \{4, 8\}$) grouped along the last axis (`axis = -1`, typically `in_features` for `[out_features, in_features]` weights) with per-group floating-point `scale` and `bias`:

$$w = \text{float32}(q) \times \text{float32}(\text{scale}) + \text{float32}(\text{bias})$$

- **Why a distinct scheme instead of overloading `zero_point_value_id`**:
  - Existing `affine-int8/v1`, `affine-int4/v1`, `affine-uint4/v1` enforce integer `zero_point_value_id` matching `storage_dtype` and compute `(float32(q) - float32(z)) * float32(s)`.
  - MLX stores an arbitrary floating-point `bias` (`fp16` / `bf16` / `fp32`) that is **not** guaranteed to be an integer multiple of `scale`. Converting `bias` to an integer zero point is lossy and breaks bit-exactness with `mx.dequantize` / `mx.quantized_matmul`.

#### 3.2 `QuantizationSpec` (`inferref/quantization/spec.py`)
- Add scheme registry:
  ```python
  MLX_AFFINE_SCHEMES = {
      "mlx-affine-uint4/v1": "uint4",
      "mlx-affine-uint8/v1": "uint8",
  }
  ```
- Add optional dataclass field on `QuantizationSpec`:
  ```python
  bias_value_id: int | None = None
  ```
- Validation rules in `QuantizationSpec.__post_init__`:
  - **For `scheme in MLX_AFFINE_SCHEMES`**:
    - `storage_dtype` MUST equal `MLX_AFFINE_SCHEMES[scheme]` (`"uint4"` or `"uint8"`).
    - `compute_dtype == "float32"`, `rounding == "nearest_even"`, `saturation == "clamp"`.
    - `bias_value_id` MUST be a valid non-negative integer (`_integer(self.bias_value_id, "bias_value_id")`) and MUST NOT equal `scale_value_id`.
    - `zero_point_value_id` MUST be `None`.
    - `codebook_value_id`, `codebook`, and `block_shape` MUST be `None`.
    - `granularity` MUST be `"per_group"`.
    - `axis` MUST be a valid axis index for `logical_shape` (normalized to `0 <= axis < len(logical_shape)`; accept `-1` only if existing `QuantizationSpec` accepts negative axes—otherwise follow existing non-negative normalized axis convention in `spec.py`).
    - `group_size` MUST be in `{32, 64, 128}` (fail-closed for other values in `v1`; MLX default is `64`).
    - `logical_shape[axis]` MUST be `>= 1` (if non-multiple of `group_size`, `ceil(dim / group_size)` matches existing `per_group` shape rule, OR if strict divisibility is required by MLX, enforce `logical_shape[axis] % group_size == 0`—**Decision**: enforce `logical_shape[axis] % group_size == 0` for `mlx-affine-*/v1` because MLX `mx.quantize` requires `shape[-1] % group_size == 0`).
  - **For all non-MLX schemes (`AFFINE_SCHEMES`, `FP8_SCHEMES`, `LUT_SCHEMES`, `nf4/v1`)**:
    - `bias_value_id` MUST be `None` (raise `QuantizationError` if set).
- Serialization (`to_dict()` / `from_dict()`):
  - Emit `"bias_value_id": self.bias_value_id` **only when `self.bias_value_id is not None`** (so existing non-MLX serialized JSON artifacts remain byte-for-byte identical).
  - Update `referenced_value_ids()` (or equivalent helper) to return `(scale_value_id, bias_value_id)` for MLX affine schemes so trace/testcase dependency pruning retains bias tensors.

#### 3.3 Reference Dequantization & Linear Execution (`inferref/quantization/reference.py`)
- Support `scheme in MLX_AFFINE_SCHEMES` in `dequantize_tensor()` / `dequantize_quantized_value()`:
  - Unpack `uint4` (via existing packed tensor codec) or read `uint8` codes, cast to `np.float32`.
  - Load `scale` and `bias` parameter tensors via `values[scale_value_id]` and `values[bias_value_id]`.
  - Allowed dtypes for `scale` and `bias`: `float32`, `float16`, `bfloat16` (convert `bfloat16` via existing `bfloat16_bytes_to_float32`; `float16` via `.astype(np.float32)`). Both MUST have identical `per_group` shape (same as `logical_shape` with `axis` replaced by `logical_shape[axis] // group_size`).
  - Expand `scale` and `bias` along `axis` by repeating `group_size` times (or reshaping to `(..., num_groups, group_size)`), compute:
    ```python
    dequant = q_f32 * scale_f32 + bias_f32
    ```
    in `float32` (explicitly `np.float32`, no implicit float64 promotion).
- Add reference linear helpers:
  - `mlx_affine_linear_w4a16(x, weight_q, ...)` / `mlx_affine_linear_w4a16_bf16(...)`
  - `mlx_affine_linear_w8a16(x, weight_q, ...)` / `mlx_affine_linear_w8a16_bf16(...)`
  - Semantics match existing W4A16/NF4 contracts: dequantize weight in `float32`, cast activation `x` (`float16` or `bfloat16`) to `float32`, compute `x @ W^T` (+ optional unquantized linear bias if contract includes it, following existing `linear/affine-w4a16/v1` convention of `(x, weight) -> (y)`), and apply a single nearest-even round back to `float16` or `bfloat16`.

#### 3.4 Built-in Contracts & Capability Tokens (`inferref/contracts/builtin.py`, `inferref/quantization/artifacts.py`)
- Add 4 built-in contracts in `inferref/contracts/builtin.py`:
  1. `linear/mlx-affine-w4a16/v1`: `inputs=("x", "weight")`, `outputs=("y",)`, `x`/`y` are `float16`, `weight` has `scheme == "mlx-affine-uint4/v1"`.
  2. `linear/mlx-affine-w4a16-bf16/v1`: `inputs=("x", "weight")`, `outputs=("y",)`, `x`/`y` are `bfloat16`, `weight` has `scheme == "mlx-affine-uint4/v1"`.
  3. `linear/mlx-affine-w8a16/v1`: `inputs=("x", "weight")`, `outputs=("y",)`, `x`/`y` are `float16`, `weight` has `scheme == "mlx-affine-uint8/v1"`.
  4. `linear/mlx-affine-w8a16-bf16/v1`: `inputs=("x", "weight")`, `outputs=("y",)`, `x`/`y` are `bfloat16`, `weight` has `scheme == "mlx-affine-uint8/v1"`.
- Register adapter capability token(s) in `inferref/quantization/artifacts.py` (following the existing pattern like `"quantization/nf4/v1/per_block"`):
  - `"quantization/mlx-affine/v1"` (umbrella capability) and granular scheme tokens `"quantization/mlx-affine-uint4/v1/per_group"`, `"quantization/mlx-affine-uint8/v1/per_group"` as appropriate for `capabilities_for_spec(spec)`.

#### 3.5 C++ Header-Only Parity (`cpp/include/inferref/quantization.hpp`)
- Extend `inferref::QuantizationSpec`:
  - Add `bool has_bias = false;` and `std::int64_t bias_value_id = -1;`.
  - Add helper `bool IsMlxAffine() const { return scheme == "mlx-affine-uint4/v1" || scheme == "mlx-affine-uint8/v1"; }`.
  - Update `operator==`, `ParameterValueIds()` (return `{scale_value_id, bias_value_id}` when `IsMlxAffine()`), and `ParseQuantizationSpec()` (allow `"bias_value_id"` in allowed JSON keys; validate mutual exclusion with `zero_point_value_id`, `granularity == "per_group"`, `group_size in {32, 64, 128}`, and `logical_shape[axis] % group_size == 0`).
- Extend `DequantizeInputToFloat32()`:
  - Handle `IsMlxAffine()` branch:
    - Unpack `uint4` (low-nibble-first, verifying tail-mask invariant) or read `uint8` into `float`.
    - Read `scale` and `bias` via `IRTensor::AsFloat32()` (supporting `float32`, `float16`, `bfloat16`).
    - Compute `static_cast<float>(q) * scale_f32 + bias_f32` per element.
- **Parity Requirement**: Add a C++ unit test (and Python-generated fixture round-trip) verifying `DequantizeInputToFloat32` produces **bit-exact** `float32` output matching Python `dequantize_tensor()` for both `uint4` and `uint8`, across `group_size in {32, 64, 128}` and scale/bias dtypes `{float32, float16, bfloat16}`.

---

### M2: Offline MLX Affine Importer (`inferref/quantization/importers/mlx.py`)

#### 3.6 MLX Storage Layout Specification
In MLX `safetensors` checkpoints (e.g., `mlx-community/*` models produced by `mlx_lm.convert -q`):
- Weight tensor `<prefix>.weight`: `dtype = uint32`, shape `(..., in_features // pack_factor)` where:
  - `bits == 4`: `pack_factor = 8` (8 unsigned 4-bit codes per `uint32`, LSB-first: code `i` is `(word >> (4 * i)) & 0xF`).
  - `bits == 8`: `pack_factor = 4` (4 unsigned 8-bit codes per `uint32`, LSB-first: code `i` is `(word >> (8 * i)) & 0xFF`).
- Scales tensor `<prefix>.scales`: `dtype in {float16, bfloat16, float32}`, shape `(..., in_features // group_size)`.
- Biases tensor `<prefix>.biases`: `dtype in {float16, bfloat16, float32}`, shape `(..., in_features // group_size)`.
- Optional layer config (`config.json` `quantization` dict): `{"group_size": 64, "bits": 4, "mode": "affine"}` (default `mode="affine"` if omitted in legacy MLX configs, fail-closed if `mode != "affine"`).

#### 3.7 Public Importer API (`inferref/quantization/importers/mlx.py`)
Mirror the conventions of `importers/awq.py`, `importers/gptq.py`, and `importers/gguf.py`:
- `unpack_mlx_uint32_weight(packed_u32: np.ndarray, *, bits: int) -> np.ndarray`:
  - Pure `numpy` vectorized LSB-first unpack:
    - For `bits == 4`: returns unpacked `uint8` values in `[0, 15]` (which `encode()` / packed tensor codec packs into InferRef `uint4` wire format) with shape `(..., packed_last * 8)`.
    - For `bits == 8`: returns `uint8` array with shape `(..., packed_last * 4)`.
  - Reject non-`uint32` input or `bits not in (4, 8)` with `QuantizationError`.
- `import_mlx_affine_weight(weight: np.ndarray, scales: np.ndarray, biases: np.ndarray, *, bits: int | None = None, group_size: int | None = None, mode: str = "affine") -> ImportedQuantizedWeight` (or matching return dataclass used by `awq.py`/`gptq.py`):
  - Infer `bits` and `group_size` automatically when omitted if unambiguous (`bits` from ratio of unpacked width vs `scales` shape or explicit arg; fail-closed if ambiguous or if `group_size not in (32, 64, 128)`).
  - Validate `mode == "affine"` (reject `"mxfp4"`, `"nvfp4"`, `"mxfp8"`, etc. with clear `QuantizationError`).
  - Validate `scales.shape == biases.shape` and `in_features == scales.shape[-1] * group_size`.
- `import_mlx_affine_linear_testcase(...) -> TestCase`:
  - Accepts either raw numpy arrays `(x, weight, scales, biases)` or a safetensors file path + layer prefix (e.g., `"model.layers.0.self_attn.q_proj"`).
  - Computes reference output `y` via M1 `mlx_affine_linear_w{4,8}a16{,_bf16}` and packages a complete `v0.4` `TestCase` with the appropriate `linear/mlx-affine-w{4,8}a16{,_bf16}/v1` contract.
- Lazy-export public entrypoints in `inferref/quantization/importers/__init__.py` and `inferref/quantization/__init__.py`.

---

### M3: Optional `inferref[mlx]` Module/Region Frontend

#### 3.8 Packaging (`pyproject.toml`)
- Add platform-aware optional dependency groups so Windows and Linux installs automatically pull the `mlx-cpu` backend (while macOS uses default Metal, and Linux CUDA users can additionally install `mlx[cuda12]` / `mlx[cuda13]`):
  ```toml
  mlx = [
      "mlx>=0.32; sys_platform == 'darwin'",
      "mlx[cpu]>=0.32; sys_platform != 'darwin'",
  ]
  mlx-lm = [
      "mlx-lm>=0.30; sys_platform == 'darwin'",
      "mlx-lm[cpu]>=0.30; sys_platform != 'darwin'",
  ]
  ```
  *(Note: Keep `mlx` and `mlx-lm` completely separate from `torch`, `hf`, and `qwen35`. Because `mlx` / `mlx-lm` require Python `>= 3.11` on PyPI, document that `inferref[mlx]` / `inferref[mlx-lm]` require Python `>= 3.11` while `inferref` core remains `>= 3.10`.)*

#### 3.9 Frontend Architecture (`inferref/frontend/mlx/`)
Create a clean parallel sibling to `inferref/frontend/pytorch/`:
- `inferref/frontend/mlx/__init__.py` — lazy exports + clear `ImportError` guidance when `mlx` is not installed.
- `inferref/frontend/mlx/convert.py` — safe `mx.array -> np.ndarray` materialization:
  - Always calls `mx.eval(arr)` before converting to `numpy`.
  - Handles `mx.bfloat16` explicitly without losing precision (cast/view raw `uint16` bytes for InferRef `bfloat16` wire representation rather than silently upcasting to `float32`).
- `inferref/frontend/mlx/hierarchical.py` — module/region-level step tracer mirroring `inferref/frontend/pytorch/hierarchical.py`:
  - Public API: `compile_mlx_step_trace(model, inputs, *, output_dir, granularity="region", include_leaf_quantization=True, ...) -> TracePackage`
  - **Scope**: Module / Region level ONLY (`TransformerBlock`, `Attention`, `MLP`, `Norm`, `Embedding`, `LMHead`, `QuantizedLinear`). Do **not** attempt fragile op-level monkey-patching of `mlx.core` primitives.
  - **Hook mechanism**: Temporarily wrap `__call__` on selected `mlx.nn.Module` instances (restoring original methods in a `try/finally` block) to capture region inputs/outputs in execution order, calling `mx.eval()` at each captured boundary so the lazy graph does not accumulate unbounded memory.
  - **Automatic Quantization Attachment**: When a captured module is `mlx.nn.QuantizedLinear` (detected via attribute/class inspection: `bits in (4, 8)`, `group_size in (32, 64, 128)`, `mode == "affine"`, and presence of `weight`, `scales`, `biases`), automatically unpack and attach `mlx-affine-uint{4,8}/v1` `QuantizationSpec` + `scales`/`biases` tensors to the trace's leaf descriptor—matching `LeafQuantization` semantics in `frontend/pytorch/hierarchical.py`.
  - **Output Contract**: Produces a standard `TracePackage` (`format_version = "1.0"`) that works seamlessly with existing `inferref alignment init / plan / run / narrow / report`, `inferref inspect`, and `inferref extract` without any downstream MLX-specific hacks.
- `inferref/frontend/mlx/mlx_lm.py` — thin convenience helper for `mlx-lm` models:
  - `trace_mlx_lm_step(model, prompt_tokens, *, cache=None, output_dir, ...)` supporting both prefill (multi-token) and single-token decode steps (with KV cache snapshot support where applicable).
  - Must remain CPU-safe on Windows/Linux: never invoke macOS/Metal-only APIs (e.g. `mx.metal.*` or wired memory limits) when `mx.default_device()` is CPU, and guard any optional `mlx_lm` imports cleanly.

#### 3.10 Diagnostics (`inferref/doctor.py` & CLI)
- Extend `inferref/doctor.py`:
  - Add optional frontend probe for `mlx` (`mlx` version, `mlx.core.default_device()`, active backend `cpu` / `metal` / `cuda`—explicitly detecting when the `mlx` wrapper is installed without a working backend such as `mlx-cpu`—and optional `mlx_lm` version).
  - Extend device validation regex from `(?:cpu|cuda|xpu)(?::[0-9]+)?` to `(?:cpu|cuda|xpu|metal)(?::[0-9]+)?`.
  - Add optional `--frontend {auto,pytorch,mlx,all}` flag (default `auto`: report installed frontends without failing when only one of PyTorch or MLX is installed).
  - Keep `DOCTOR_FORMAT = "inferref-doctor"` and backward-compatible JSON structure (add additive `frontends` section rather than breaking existing `torch` keys).

---

### M4: `evaluation_mcp.py` Tool Parity (0.13 Follow-Up Closure)

#### 3.11 Current Gap
`inferref/agent/mcp_server.py` exposes 14 tools (including `inferref_alignment_init`, `plan`, `run`, `status`, `summary`, `narrow`, `note`, `report`, and `inferref_verify_patch`), whereas `inferref/agent/evaluation_mcp.py` currently exposes only 3 tools (`inferref_capabilities`, `inferref_context`, `inferref_run_engine`). As a result, blind-repair evaluation benchmarks cannot evaluate agents on `0.13`'s 2D alignment workflow or patch verification loop.

#### 3.12 Required Additions
- In `inferref/agent/evaluation.py` (`EvaluationSession`):
  - Add blind-oracle-safe session methods backed by opaque `eval://` URIs (never returning filesystem paths to oracle traces/testcases or raw reference payloads):
    - `alignment_init(...)` (if benchmark provides a visible hierarchical trace URI)
    - `alignment_plan(session_uri, ...)`
    - `alignment_run(session_uri, ...)`
    - `alignment_status(session_uri)`
    - `alignment_summary(session_uri)`
    - `alignment_narrow(session_uri, ...)`
    - `alignment_note(session_uri, ...)`
    - `alignment_report(session_uri, ...)`
    - `verify_patch(...)` (runs candidate verification against the visible benchmark oracle and records audit events)
  - For benchmarks that only define single-testcase repair (no hierarchical trace), alignment tools MUST return a clean structured `AgentResponse` error (`status="error"`, actionable code) rather than crashing or leaking host paths.
- In `inferref/agent/evaluation_mcp.py` (`create_evaluation_server`):
  - Register the above tools with signatures aligned to `mcp_server.py`.
  - Route every call through `session.audit(tool_name, response)` and `sanitize_evaluation_response(response, session.diagnostic_mode).to_dict()`.
  - Update server `instructions` and `capabilities()` response to advertise available evaluation tools accurately.

---

## 4. Verification & Test Matrix

| Layer | Test File(s) | Environment | Key Assertions |
|---|---|---|---|
| **M1 Python ABI** | `tests/test_quantization_mlx_affine.py` | Core (`numpy` only, Win/Linux/macOS) | `QuantizationSpec` validation (valid/invalid `group_size`, `bias_value_id` vs `zero_point_value_id` mutual exclusion, JSON round-trip without mutating non-MLX payloads), `dequantize_tensor` exact math for `uint4`/`uint8` × `{fp32, fp16, bf16}`, 4 linear contracts pass/fail-closed |
| **M1 C++ Parity** | `cpp/tests/` (extend existing C++ quantization tests) | C++17 toolchain | `ParseQuantizationSpec` + `DequantizeInputToFloat32` bit-exact match against Python golden vectors for `mlx-affine-uint4/v1` and `mlx-affine-uint8/v1` |
| **M2 Importer** | `tests/test_importer_mlx.py` | Core (`numpy` only) | `uint32` LSB-first 4-bit/8-bit unpacking, `scales`/`biases` dtype handling (`fp16`/`bf16`/`fp32`), `v0.4` `TestCase` generation & round-trip reload, fail-closed on 2/3/6-bit, non-`affine` mode, missing `biases`, bad shapes |
| **M3 Frontend (Mock)** | `tests/test_frontend_mlx_unit.py` | Core (`numpy` only, Win/Linux/macOS) | Fake-MLX module hierarchy -> `TracePackage` `1.0` -> `inferref alignment` 2D narrowing works end-to-end; `QuantizedLinear` leaf quantization attached; `bfloat16` raw byte preservation; `mx.eval()` called at region boundaries; `doctor` `--frontend` & `metal` regex |
| **M3 Frontend (Real)** | `tests/test_frontend_mlx_integration.py` (`@pytest.mark.mlx`) | Windows/Linux `mlx[cpu]` or macOS | Real `mlx.nn.QuantizedLinear` (4-bit & 8-bit, `group_size=64`) output matches `dequantize_tensor` / `mlx_affine_linear_*` within tolerance; real `mx.quantize` -> `import_mlx_affine_weight` -> `dequantize_tensor` bit-exact parity with `mx.dequantize` |
| **M4 Evaluation MCP** | `tests/test_evaluation_mcp_parity.py` | `inferref[agent]` | All new tools registered, audited, and sanitized; zero reference payload or host-path leakage; single-testcase benchmarks fail cleanly on alignment tools; hierarchical evaluation benchmark completes narrow + `verify_patch` |

---

## 5. Documentation & Version Alignment Checklist (Per `0.13.2` Standards)

Before tagging `0.14.0`:
1. Bump version to `0.14.0` in `pyproject.toml` and `inferref/ir/version.py` (`INFERREF_VERSION`).
2. Update `README.md` (using absolute GitHub URLs per `0.13.2` convention), `docs/index.md`, `CHANGELOG.md`, and any agent/skill docs to document:
   - `mlx-affine-uint4/v1`, `mlx-affine-uint8/v1`, and the 4 `linear/mlx-affine-*` contracts.
   - `inferref[mlx]` installation (explicitly noting official MLX platform support: macOS Apple Silicon, Windows/Linux `mlx[cpu]` (Python `>= 3.11`), and Linux CUDA).
   - Updated `evaluation_mcp.py` tool list.
3. Run `ruff check` and full `pytest` suite (plus C++ tests if compiler is present).

---

## 6. Agent Dispatch Briefs (Parallel-Friendly Execution Plan)

You can dispatch the work across 3–4 focused agent runs in dependency order:

### Brief A — M1 Core ABI, Contracts & C++ Parity (Run First)
- **Goal**: Implement `mlx-affine-uint4/v1` and `mlx-affine-uint8/v1` across Python core and C++ header.
- **Files**: `inferref/quantization/spec.py`, `inferref/quantization/reference.py`, `inferref/quantization/artifacts.py`, `inferref/contracts/builtin.py`, `cpp/include/inferref/quantization.hpp`, plus Python & C++ tests.
- **Acceptance**: All existing `0.13.2` tests remain green; new Python + C++ bit-exact parity tests pass for `uint4`/`uint8`, `group_size in {32, 64, 128}`, and `fp32`/`fp16`/`bf16` scales & biases.

### Brief B — M2 Offline MLX Importer (Depends on Brief A)
- **Goal**: Implement pure-numpy `inferref/quantization/importers/mlx.py` and lazy exports.
- **Files**: `inferref/quantization/importers/mlx.py`, `inferref/quantization/importers/__init__.py`, `inferref/quantization/__init__.py`, `tests/test_importer_mlx.py`.
- **Acceptance**: Vectorized LSB-first `uint32` unpacking for 4-bit/8-bit, safetensors/dict loading, `v0.4` `TestCase` creation, strict fail-closed negative tests.

### Brief C — M3 `inferref[mlx]` Frontend & `doctor` Update (Depends on Brief A & B)
- **Goal**: Implement module/region-level `inferref/frontend/mlx/` producing `TracePackage` `1.0`, `mlx-lm` step helper, `pyproject.toml` extras, and `inferref/doctor.py` updates.
- **Files**: `pyproject.toml`, `inferref/frontend/mlx/*`, `inferref/doctor.py`, CLI wiring, `tests/test_frontend_mlx_unit.py`, `tests/test_frontend_mlx_integration.py`.
- **Acceptance**: Fake-MLX unit suite passes on Windows/Linux without `mlx` installed; `@pytest.mark.mlx` integration tests pass on Windows/Linux `mlx[cpu]` or macOS; zero `torch` import in any MLX frontend path.

### Brief D — M4 `evaluation_mcp.py` Parity & Release Alignment (Independent; Can Run in Parallel with B/C)
- **Goal**: Expose `inferref_alignment_*` and `inferref_verify_patch` in `evaluation_mcp.py` via blind-oracle `EvaluationSession`, then perform `0.14.0` version/doc alignment once A–C merge.
- **Files**: `inferref/agent/evaluation.py`, `inferref/agent/evaluation_mcp.py`, `tests/test_evaluation_mcp_parity.py`, `README.md`, `CHANGELOG.md`, `pyproject.toml`, `inferref/ir/version.py`.
- **Acceptance**: All evaluation MCP calls are audited and sanitized with zero oracle leakage; `ruff check` and full `pytest` pass.