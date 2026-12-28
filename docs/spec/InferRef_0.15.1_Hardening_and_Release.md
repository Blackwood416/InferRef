# InferRef 0.15.1 Specification — C++ MoE Sparse Dequant, MLX Capability Probing & Engineering Consolidation

- **Status**: Implemented in `0.15.1` (released 2026-12-28)
- **Baseline**: InferRef `0.15.0` + post-`0.15.0` hardening PRs (`#36`–`#55` on `main`: Ruff/mypy ratchet, CircleCI matrix expansion, C++ ASan/UBSan + standalone header & `find_package` smoke tests, Windows/MLX CI compatibility)
- **Primary Motivation**: Consolidate InferRef's tooling reliability for active production use in downstream inference engines (such as **Aila**, which now uses MLX Affine and MXFP4 formats) by adding C++ sparse MoE expert-slice dequantization, finer MLX runtime capability probing, Windows CMake consumer CI parity, and clean `0.15.1` release packaging.

---

## 1. Hard Invariants

1. **Zero Wire / ABI Breaking Changes**:
   - Do **not** bump `FORMAT_VERSION`, `QUANTIZED_FORMAT_VERSION`, `QUANTIZED_TESTCASE_VERSION`, or `PACKED_TENSOR_FORMAT_VERSION`.
   - Keep all existing `0.15.0` Python and C++ APIs, JSON schemas, and binary formats backward-compatible.
2. **Static Analysis & Ratchet Compliance**:
   - All Python changes MUST pass `ruff check` (`E9, E722, F, EXE, B, UP`), `mypy==2.4.1`, and `.circleci/check_ci.py` **mypy suppression ratchet** with zero new `type: ignore` suppressions.
3. **Header-Only C++17/C++20 Cleanliness**:
   - All C++ additions MUST remain header-only, compile cleanly under `-Wall -Wextra -Werror` in both C++17 and C++20 standalone header checks, and pass Debug ASan + UBSan self-tests.
4. **Core Remains Zero-Framework**:
   - Core (`inferref` without extras) MUST stay `numpy`-only with zero `torch` or `mlx` runtime dependency.

---

## 2. Scope Overview (Milestones M1–M4)

| Milestone | Scope | Primary Files |
|---|---|---|
| **M1** | C++ Sparse MoE Expert-Slice Dequantization (`DequantizeExpertSliceToFloat32`) for 3D `[E, O, I]` MLX Affine & Microscaling Weights | `cpp/include/inferref/quantization.hpp`, `cpp/examples/quantization_selftest/main.cpp`, `tests/cpp/` |
| **M2** | Fine-Grained MLX Capability Probing (`nvfp4_global_scale_matmul`) in `doctor.py` & Cross-Version Fail-Closed Handling | `inferref/doctor.py`, `inferref/frontend/mlx/hierarchical.py`, `tests/mlx/` |
| **M3** | Packaging (`Python :: 3.11`), Windows CMake Consumer CI Symmetry & Repo Hygiene | `pyproject.toml`, `.circleci/config.yml`, `.gitignore`, historical spec status headers |
| **M4** | Verify/Close Any Remaining Historical Backlog Items (`evaluation_mcp` F4/F6/F7/F8, `cpp_lut_q2_kernel`) & `0.15.1` Release Consolidation | `inferref/agent/`, `CHANGELOG.md`, `docs/releases/0.15.1.md`, `docs/index.md`, `pyproject.toml`, `inferref/ir/version.py` |

---

## 3. Detailed Technical Specification

### M1: C++ Sparse MoE Expert-Slice Dequantization (`cpp/include/inferref/quantization.hpp`)

#### 3.1 Problem
Python `switch_linear_mlx_reference()` (`0.15.0`) already dequantizes only active experts from 3D `[num_experts, out_features, in_features]` weights (`axis == 2`). In C++, `DequantizeInputToFloat32()` currently dequantizes the entire tensor at once—forcing engines like **Aila** to expand an entire 64–256 expert MoE weight tensor into float32 RAM just to verify a single expert kernel slice.

#### 3.2 Public C++ API
Add a header-only helper in namespace `inferref` inside `cpp/include/inferref/quantization.hpp`:
```cpp
// Dequantize a single expert slice [expert_idx, :, :] from a rank-3
// [num_experts, out_features, in_features] quantized tensor (axis == 2)
// into a contiguous [out_features, in_features] float32 IRTensor.
// Supports all MLX Affine (2/3/4/5/6/8-bit) and MLX Microscaling
// (mxfp4, mxfp8, nvfp4) schemes without materializing inactive experts.
inline IRTensor DequantizeExpertSliceToFloat32(
    const IRTensor& weight,
    const QuantizationSpec& spec,
    std::int64_t expert_idx,
    const std::unordered_map<std::int64_t, IRTensor>& parameter_tensors);
```
*(Match the exact parameter-map signature / overload conventions already used by `DequantizeInputToFloat32` in `quantization.hpp`.)*

#### 3.3 Exact Semantics & Fail-Closed Rules
- **Validation**:
  - Require `spec.logical_shape.size() == 3`, `spec.axis == 2`, and `spec.IsMlxAffine() || spec.IsMlxMicroscaling()`.
  - Require `0 <= expert_idx < spec.logical_shape[0]` (throw `std::out_of_range` / `std::invalid_argument` on negative or out-of-range `expert_idx`).
  - Validate parameter tensor shapes: `scales` (and `biases` for affine) MUST have shape `(E, O, I / group_size)`; optional `global_scale` for `mlx-nvfp4/v1` MUST be scalar (`shape == {}` or 1-element scalar matching existing `DequantizeInputToFloat32` rules) and MUST NOT be sliced by `expert_idx`.
- **Sparse Slicing Without Full Materialization**:
  - Compute the exact byte/element offset of expert `expert_idx` directly in packed storage (`uint2`, `uint4`) or byte storage (`uint8`, `float8_e4m3fn`):
    - Because `I % group_size == 0` and `group_size in {16, 32, 64, 128}`, each expert's total element count `O * I` is ALWAYS divisible by `4` (for `uint2`) and `2` (for `uint4`), so every expert slice starts on an **exact byte boundary** in `PACKED_TENSOR_FORMAT_VERSION = 2`! Assert this invariant explicitly before slicing.
  - Decode only the `O * I` codes and `O * (I / group_size)` scales (and biases for affine) for `expert_idx`, reusing the exact same inner `float32` arithmetic and `CodeRange()` / `DecodeE8M0()` / `FP4_E2M1` / `global_scale / 2688.0f` / `RequireFiniteResult` helpers as `DequantizeInputToFloat32`.
- **Bit-Exact Parity**:
  - Output tensor MUST have `dtype == DataType::kFloat32`, `shape == {O, I}`, and match `DequantizeInputToFloat32(weight, ...)[expert_idx]` and Python `switch_linear_mlx_reference` expert weights **bit-for-bit**.

---

### M2: Fine-Grained MLX Capability Probing & `nvfp4` `global_scale` Diagnostics

#### 3.4 `inferref/doctor.py`
- Under the existing additive `frontends.mlx` report, add a `capabilities` dictionary probing:
  - `affine_bits`: supported bit-widths detected/verified (or static contract list `[2, 3, 4, 5, 6, 8]`).
  - `mxfp4`: boolean (whether `mx.quantize` supports `mode="mxfp4"`).
  - `mxfp8`: boolean (whether `mx.quantize` supports `mode="mxfp8"`).
  - `nvfp4`: boolean (whether `mx.quantize` supports `mode="nvfp4"`).
  - `nvfp4_global_scale_matmul`: boolean (probed safely via `inspect.signature` or tiny CPU probe on `mx.quantized_matmul` / `mx.dequantize` to detect MLX builds that lack `global_scale` support in `quantized_matmul`).
- Keep all existing `doctor` JSON keys backward-compatible and ensure the probe never crashes when `mlx` is absent or missing a backend.

#### 3.5 `inferref/frontend/mlx/hierarchical.py`
- Keep `mxfp4`, `mxfp8`, and `affine` completely unaffected across MLX versions.
- If a traced `nvfp4` module exposes a non-`None` `global_scale` on an MLX build whose runtime lacks `global_scale` matmul support, raise a clear, actionable `HierarchicalTraceError` (or document/surface the exact version requirement) rather than letting an obscure `TypeError` leak from inside MLX.

---

### M3: Packaging, Windows CMake Consumer CI & Repo Hygiene

#### 3.6 `pyproject.toml`
- Add `"Programming Language :: Python :: 3.11"` to `[project].classifiers` (currently lists `3.10`, `3.12`, `3.13`, omitting `3.11` even though MLX requires `>= 3.11`).

#### 3.7 Windows CMake Consumer Smoke Test (`.circleci/config.yml`)
- Mirror `cpp-linux`'s `cmake --install` + `find_package(inferref_cpp CONFIG REQUIRED)` (and `add_subdirectory` consumer) check in a Windows C++ job (or extend existing Windows C++ CI if present) using MSVC / Ninja so Windows downstream consumers (like **Aila**) are continuously verified.

#### 3.8 Repository Hygiene
- Ensure `.gitignore` covers `.scratch/` and `cpp/build*` so local scratch builds never pollute the working tree or get accidentally committed.
- Update the `- **Status**: Draft Specification` line on already-shipped historical specs (`docs/spec/InferRef_0.14.3_MLX_Affine_Full_Bitwidths.md` and `docs/spec/InferRef_0.15_MLX_Microscaling_and_MoE.md`) to `Implemented`, leaving their technical content untouched.

---

### M4: Backlog Verification & `0.15.1` Release Consolidation

#### 3.9 Historical Backlog Check (Verify Before Editing)
- Check whether any of the previously noted follow-up items remain open after PRs `#36`–`#55`:
  1. `evaluation_mcp.py` items `F4/F6/F7/F8` (check current `inferref/agent/evaluation.py` and `evaluation_mcp.py` first; close any still-open gap without breaking blind-oracle isolation or mypy ratchet).
  2. `cpp_lut_q2_kernel` unified `evaluate` path (close if still open and low-risk; otherwise document explicitly as deferred to `0.16.0`).

#### 3.10 `0.15.1` Version & Release Notes
- Bump version to `0.15.1` in `pyproject.toml` and `inferref/ir/version.py` (`INFERREF_VERSION`).
- Write `docs/releases/0.15.1.md` and update `CHANGELOG.md` and `docs/index.md` to cleanly summarize **both** the post-`0.15.0` Stitch Loop hardening wave (PRs `#36`–`#55`: CI matrix, Ruff/mypy ratchet, C++ ASan/UBSan + standalone headers + `find_package`, core/alignment/agent fixes) **and** M1–M4 of this spec.

---

## 4. Verification & Test Matrix

| Layer | Target / Test File | Key Assertions |
|---|---|---|
| **M1 C++ Sparse MoE** | `cpp/examples/quantization_selftest/main.cpp` (and CTest) | `DequantizeExpertSliceToFloat32` bit-exact match vs `DequantizeInputToFloat32` slice for `mlx-affine-uint{2,3,4,5,6,8}/v1` and `mlx-{mxfp4,mxfp8,nvfp4}/v1` (with & without `global_scale`); out-of-range `expert_idx` throws; non-3D or `axis != 2` throws; passes Debug ASan + UBSan and C++17/C++20 standalone header checks |
| **M2 MLX Doctor** | `tests/core/test_doctor.py` & `tests/mlx/` | Additive `frontends.mlx.capabilities` schema validated with mock & real `mlx-cpu`; no crash when `mlx` missing or backend missing; `nvfp4_global_scale_matmul` accurately reported |
| **M3 Packaging & CI** | `tests/core/` + CircleCI | `Python :: 3.11` present in package metadata; Windows CMake `add_subdirectory` + `find_package(inferref_cpp CONFIG REQUIRED)` consumer builds and runs cleanly |
| **M4 Release Gate** | Full local / CI suite | `ruff check`, `mypy`, `.circleci/check_ci.py` mypy suppression ratchet, `pytest tests/core`, `pytest -m mlx tests/mlx`, `pytest tests/agent`, and C++ CTest all green |

---

## 5. Agent Dispatch Briefs

- **Brief A — M1 C++ `DequantizeExpertSliceToFloat32` (Run First)**:
  - Implement sparse expert-slice dequantization in `cpp/include/inferref/quantization.hpp` and add comprehensive self-tests (Affine `2/3/4/5/6/8-bit` + `mxfp4`/`mxfp8`/`nvfp4` + negative tests) in `cpp/examples/quantization_selftest/main.cpp`. Verify C++17/C++20 `-Werror` and ASan/UBSan.
- **Brief B — M2 MLX Capability Probing (Parallel with A)**:
  - Extend `inferref/doctor.py` with additive `frontends.mlx.capabilities` (including `nvfp4_global_scale_matmul`) and add clean mock + real-MLX tests while keeping mypy ratchet green.
- **Brief C — M3 Packaging, Windows CMake Consumer CI & Repo Hygiene (Parallel with A/B)**:
  - Add `Python :: 3.11` classifier in `pyproject.toml`, verify `.gitignore` excludes `.scratch/` and `cpp/build*`, add Windows CMake consumer smoke test in `.circleci/config.yml`, and mark shipped `0.14.3`/`0.15.0` specs as `Implemented`.
- **Brief D — M4 Backlog Check & `0.15.1` Release Consolidation (Depends on A–C)**:
  - Audit and close any remaining open items (`evaluation_mcp` F4/F6/F7/F8, `cpp_lut_q2_kernel`), bump version to `0.15.1`, write `CHANGELOG.md` + `docs/releases/0.15.1.md` + `docs/index.md`, and run full verification gates.