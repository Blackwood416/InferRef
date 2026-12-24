# InferRef 0.15.0 Specification — MLX Microscaling Formats (`mxfp4` / `mxfp8` / `nvfp4`) & MoE `QuantizedSwitchLinear`

- **Status**: Implemented in `0.15.0` (released 2026-12-24)
- **Release notes**: [InferRef 0.15.0](../releases/0.15.0.md)
- **Implementation freeze**: [InferRef_0.15_MLX_Microscaling_and_MoE_Contract.md](InferRef_0.15_MLX_Microscaling_and_MoE_Contract.md) and [execution plan](InferRef_0.15_Execution_Plan.md)
- **Baseline**: InferRef `0.14.3` (complete MLX Affine `2/3/4/5/6/8-bit`, `FORMAT_VERSION = "0.1"`, `QUANTIZED_FORMAT_VERSION = "1.0"`, `QUANTIZED_TESTCASE_VERSION = "0.4"`, `PACKED_TENSOR_FORMAT_VERSION = 2`)
- **Primary Motivation**:
  1. Complete MLX `0.32/0.33` quantization format coverage by adding the **Microscaling floating-point family** (`mxfp4`, `mxfp8`, `nvfp4`).
  2. Unlock end-to-end hierarchical tracing, 2D alignment, and offline `v0.4 TestCase` verification for **MLX MoE models** (such as Qwen4-35B-A3B and Qwen3.8-Flash-Next) via first-class **`QuantizedSwitchLinear`** support.

---

## 1. Hard Invariants & Wire Strategy

1. **Zero Wire Dtype / Binary Version Bump**:
   - Do **not** bump `FORMAT_VERSION`, `QUANTIZED_FORMAT_VERSION`, `QUANTIZED_TESTCASE_VERSION`, or `PACKED_TENSOR_FORMAT_VERSION`.
   - Reuse already-frozen wire dtypes in `inferref/ir/dtypes.py` and `cpp/include/inferref/irtensor.hpp`:
     - `uint4` (wire code `19`, packed) for FP4 E2M1 4-bit codes (`mxfp4`, `nvfp4`).
     - `float8_e4m3fn` (wire code `16`) for FP8 E4M3 weights (`mxfp8`) and FP8 E4M3 scales (`nvfp4`).
     - `uint8` (wire code `6`) for E8M0 exponent scales (`mxfp4`, `mxfp8`), interpreted by scheme semantics.
2. **Core Stays Pure NumPy + Header-Only C++**:
   - All `mxfp4`, `mxfp8`, `nvfp4`, and `QuantizedSwitchLinear` math, validation, importing, and C++ dequantization MUST run with zero `mlx` or `torch` runtime dependency.
3. **Fail-Closed Everywhere**:
   - Reject E8M0 `0xFF` (NaN), FP8 E4M3 `0x7F`/`0xFF` (NaN), non-finite `global_scale`, `bias_value_id != None` on Microscaling schemes, `zero_point_value_id != None`, invalid `group_size`, non-divisible `logical_shape[axis]`, or unknown multi-input quantized modules.
4. **Backward Compatibility**:
   - Existing `0.13.x` / `0.14.x` JSON descriptors remain byte-for-byte identical: optional `global_scale_value_id` is emitted **only** when set on `mlx-nvfp4/v1`.

---

## 2. Scope Overview (Milestones M1–M4)

| Milestone | Scope | Primary Files |
|---|---|---|
| **M1** | Microscaling ABI (`mlx-mxfp4/v1`, `mlx-mxfp8/v1`, `mlx-nvfp4/v1`), Python Reference, Built-in Contracts & C++ `quantization.hpp` Parity | `inferref/quantization/spec.py`, `reference.py`, `artifacts.py`, `inferref/contracts/builtin.py`, `cpp/include/inferref/quantization.hpp` |
| **M2** | Offline MLX Microscaling Importer (`(weight, scales)` 2-tuple + optional `global_scale` → `v0.4 TestCase`) | `inferref/quantization/importers/mlx.py`, `inferref/quantization/__init__.py` |
| **M3** | MoE `QuantizedSwitchLinear` (3D `[E, O, I]` weights, `(x, indices)` reference, contracts & `frontend/mlx/hierarchical.py` capture) | `inferref/quantization/reference.py`, `inferref/contracts/builtin.py`, `inferref/frontend/mlx/hierarchical.py` |
| **M4** | `inferref[mlx]` Frontend Microscaling Support, Real-MLX Bit-Exact Parity Suite & `0.15.0` Release Alignment | `inferref/frontend/mlx/hierarchical.py`, `tests/test_quantization_mlx_microscaling.py`, `tests/test_mlx_moe.py`, `tests/test_frontend_mlx_integration.py`, `docs/`, `CHANGELOG.md` |

---

## 3. Detailed Technical Specification

### M1: MLX Microscaling ABI, Exact Math & C++ Parity

#### 3.1 Scheme Matrix

| Scheme | `storage_dtype` | `group_size` | Scale Wire Dtype | Bias | Optional `global_scale_value_id` | Effective BPW |
|---|---|---|---|---|---|---|
| `mlx-mxfp4/v1` | `uint4` (FP4 E2M1 codes `0..15`) | `32` (fixed) | `uint8` (OCP E8M0) | None | Forbidden | `4.25` |
| `mlx-mxfp8/v1` | `float8_e4m3fn` | `32` (fixed) | `uint8` (OCP E8M0) | None | Forbidden | `8.25` |
| `mlx-nvfp4/v1` | `uint4` (FP4 E2M1 codes `0..15`) | `16` (fixed) | `float8_e4m3fn` | None | Optional (`float32`, shape `()`) | `4.50` |

#### 3.2 Exact Decoding Formulas (Python & C++ MUST Match Bit-for-Bit)

1. **FP4 E2M1 16-Entry LUT** (sign bit `b3`, 2-bit exponent `b2b1` bias `1`, 1-bit mantissa `b0`, no Inf/NaN):
   ```python
   FP4_E2M1_TABLE: tuple[float, ...] = (
        0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
       -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
   )
   ```
2. **OCP E8M0 Scale Decoding** (`uint8` byte `e`):
   - `e == 255` (`0xFF`): **fail-closed** (`QuantizationError` / C++ throw; E8M0 NaN).
   - `e == 0`: exact subnormal `float32` value $2^{-127}$ (`0x00400000` bits, i.e., `std::ldexp(1.0f, -127)` in C++ / `np.ldexp(np.float32(1.0), -127)` in Python). **Warning**: do NOT compute `(e << 23)` for `e == 0`—that yields `0.0` instead of $2^{-127}$!
   - `1 <= e <= 254`: exact normal `float32` value $2^{e - 127}$ (`uint32(e) << 23` reinterpreted as `float32`, equivalent to `ldexp(1.0f, e - 127)`).
3. **FP8 E4M3 Scale Decoding** (`float8_e4m3fn` for `mlx-nvfp4/v1`):
   - Reuse InferRef's existing `float8_e4m3fn` → `float32` decoder in both Python and C++.
   - Reject `0x7F` and `0xFF` (NaN) and any non-finite decoded value (fail-closed).
4. **Elementwise Dequantization (`float32`)**:
   - `mlx-mxfp4/v1`: `w = FP4_E2M1_TABLE[code] * decode_e8m0(scale[group_idx])`
   - `mlx-mxfp8/v1`: `w = decode_fp8_e4m3fn(code) * decode_e8m0(scale[group_idx])`
   - `mlx-nvfp4/v1`:
     - Without `global_scale_value_id`: `w = FP4_E2M1_TABLE[code] * decode_fp8_e4m3fn(scale[group_idx])`
     - With `global_scale_value_id`: decode `global_scale` (`float32`, shape `()`, finite, `> 0` or exact sign policy matching MLX) and apply exact MLX `mx.dequantize(..., mode="nvfp4", global_scale=...)` arithmetic order. **Implementation Requirement**: verify the exact `global_scale` formula (and MLX's `amax` unit convention vs NVIDIA's `amax / (448 * 6)`) directly against live `mlx-cpu` `mx.dequantize(..., mode="nvfp4", global_scale=...)` during M1/M4 testing so Python, C++, and MLX match bit-for-bit.
   - All results MUST pass `RequireFiniteResult` (fail-closed on overflow to Inf/NaN).

#### 3.3 `QuantizationSpec` (`inferref/quantization/spec.py`) & C++ (`cpp/include/inferref/quantization.hpp`)
- Add scheme registry:
  ```python
  MLX_MICROSCALING_SCHEMES: dict[str, str] = {
      "mlx-mxfp4/v1": "uint4",
      "mlx-mxfp8/v1": "float8_e4m3fn",
      "mlx-nvfp4/v1": "uint4",
  }
  MLX_MICROSCALING_GROUP_SIZE: dict[str, int] = {
      "mlx-mxfp4/v1": 32,
      "mlx-mxfp8/v1": 32,
      "mlx-nvfp4/v1": 16,
  }
  ```
- Add optional field on `QuantizationSpec`:
  ```python
  global_scale_value_id: int | None = None
  ```
- Validation rules:
  - `global_scale_value_id` is allowed **only** on `mlx-nvfp4/v1`; if set, must be a non-negative integer distinct from `scale_value_id`.
  - For all 3 Microscaling schemes: `granularity == "per_group"`, `group_size == MLX_MICROSCALING_GROUP_SIZE[scheme]`, `logical_shape[axis] % group_size == 0`, `bias_value_id is None`, `zero_point_value_id is None`, `codebook_value_id is None`, `codebook is None`, `block_shape is None`.
  - `to_dict()` emits `"global_scale_value_id"` **only when `self.global_scale_value_id is not None`**.
  - `parameter_value_ids` returns `(scale_value_id,)` or `(scale_value_id, global_scale_value_id)`.
- Mirror all fields, `IsMlxMicroscaling()`, `ParseQuantizationSpec()`, and `DequantizeInputToFloat32()` in `cpp/include/inferref/quantization.hpp` (including exact `FP4_E2M1_TABLE` and `DecodeE8M0` with the `e == 0 -> ldexp(1.0f, -127)` edge case).

#### 3.4 Built-in Contracts & Capabilities (`inferref/contracts/builtin.py`, `inferref/quantization/artifacts.py`)
- Add 6 built-in linear contracts:
  - `linear/mlx-mxfp4-w4a16/v1`, `linear/mlx-mxfp4-w4a16-bf16/v1`
  - `linear/mlx-mxfp8-w8a16/v1`, `linear/mlx-mxfp8-w8a16-bf16/v1`
  - `linear/mlx-nvfp4-w4a16/v1`, `linear/mlx-nvfp4-w4a16-bf16/v1`
- Add reference helpers + consistent `linear_*_reference` aliases in `reference.py` and lazy-export in `inferref/quantization/__init__.py`.
- Register adapter capabilities: `"quantization/mlx-microscaling/v1"` plus per-scheme tokens `"quantization/mlx-mxfp4/v1/per_group"`, `"quantization/mlx-mxfp8/v1/per_group"`, `"quantization/mlx-nvfp4/v1/per_group"`.

---

### M2: Offline MLX Microscaling Importer (`inferref/quantization/importers/mlx.py`)

- In MLX checkpoints (`mx.quantize(..., mode=...)` for `mxfp4`, `mxfp8`, `nvfp4`):
  - Weights are stored as 2-tuple `(weight, scales)` with **no** `biases` tensor.
  - `weight` is `uint32` packed LSB-first (`bits = 4` → 8 nibbles per `uint32` for `mxfp4`/`nvfp4`; `bits = 8` → 4 bytes per `uint32` for `mxfp8`).
  - `scales` is `uint8` of shape `(..., in_features // group_size)` (raw E8M0 bytes for `mxfp4`/`mxfp8`; raw FP8 E4M3 bytes for `nvfp4`).
- Add public importer functions:
  - `import_mlx_microscaling_weight(weight, scales, *, mode, scale_value_id, global_scale=None, global_scale_value_id=None, group_size=None) -> ImportedQuantization`:
    - `mode` MUST be one of `"mxfp4"`, `"mxfp8"`, `"nvfp4"`.
    - Reuse bounded-memory chunked `unpack_mlx_uint32_weight` (`bits=4` for `mxfp4`/`nvfp4`, `bits=8` for `mxfp8`).
    - For `mxfp8`, store unpacked bytes as `float8_e4m3fn` carrier (validating no NaN bytes `0x7F`/`0xFF`).
    - For `nvfp4`, store `scales` as `float8_e4m3fn` carrier (validating no NaN bytes) and validate optional `global_scale` (`float32`, shape `()`, finite).
    - For `mxfp4` / `mxfp8`, reject `global_scale is not None` and validate `scales` has no `0xFF` bytes.
  - `import_mlx_microscaling_linear_testcase(...) -> ExtractedTestcase`:
    - Supports both numpy arrays and `safetensors_path + layer_prefix` (reading `<prefix>.weight` and `<prefix>.scales`, failing closed if `<prefix>.biases` is unexpectedly required or missing required keys).

---

### M3: First-Class MoE `QuantizedSwitchLinear` Support

#### 3.5 Motivation & Semantics
In `mlx-lm` MoE models (Qwen4-35B-A3B, Qwen3.8-Flash-Next, DeepSeek, Mixtral), routed experts use `QuantizedSwitchLinear` (calling `mx.gather_qmm`):
- **Inputs**:
  - `x`: activation tensor, shape `(..., D_in)` (typically `(B, T, 1, D_in)` or `(B, T, K, D_in)` or `(N, D_in)`).
  - `indices`: integer expert index tensor (`int32` / `uint32` / `int64`), broadcast-compatible with leading dims of `x`, values in `[0, num_experts - 1]`.
- **Weights**:
  - `weight`: 3D quantized tensor of logical shape `(num_experts, D_out, D_in)` with `QuantizationSpec(..., axis=2, group_size=...)` supporting **both** MLX Affine (`2/3/4/5/6/8-bit`) and MLX Microscaling (`mxfp4`, `mxfp8`, `nvfp4`).
  - `scales` (and `biases` for affine): shape `(num_experts, D_out, D_in // group_size)`.
  - Optional unquantized `bias`: shape `(num_experts, D_out)`.
- **Reference Computation (`switch_linear_mlx_reference` in `reference.py`)**:
  - Validate `indices` bounds (`0 <= idx < num_experts`, fail-closed on out-of-range index).
  - For each unique active expert `e` present in `indices` (avoiding full dequantization of inactive experts to keep RAM low on 64–256 expert models!):
    - Dequantize only expert slice `weight[e]` (shape `(D_out, D_in)`) in `float32`.
    - Compute `float32(x_e) @ float32(W_e).T` (+ `float32(bias[e])` if present) and round once to activation dtype (`float16` or `bfloat16`).
- **Built-in MoE Contracts (`inferref/contracts/builtin.py`)**:
  - Add `moe/mlx-switch-linear-affine-w4a16/v1`, `moe/mlx-switch-linear-affine-w4a16-bf16/v1`, `moe/mlx-switch-linear-affine-w8a16/v1`, `moe/mlx-switch-linear-affine-w8a16-bf16/v1` (and parameterized/extensible builder covering `w2/w3/w5/w6` + `mxfp4/mxfp8/nvfp4`), with `inputs=("x", "indices", "weight")`, `outputs=("y",)`, and capability `"moe/mlx-switch-linear/v1"`.

#### 3.6 MLX Frontend Capture (`inferref/frontend/mlx/hierarchical.py`)
- Recognize `QuantizedSwitchLinear` explicitly (`class_name == "QuantizedSwitchLinear"` or explicit `QUANTIZED_SWITCH_LINEAR` leaf kind):
  - Validate `weight` is 3D `(E, O, I)` and `len(frame.input_ids) >= 2` (`x` and `indices`, plus optional `lhs_indices`/`rhs_indices` if passed).
  - Emit `op = "QuantizedSwitchLinear"` with `positional = (TensorRef(x_id), TensorRef(indices_id), ..., TensorRef(weight_id))` (preserving **every** dynamic input—never dropping expert indices!) and attach the 3D `QuantizationSpec` (`axis=2`).
  - **Keep the `0.14.2` fail-closed guard** for any *unrecognized* multi-input quantized module or unsupported weight rank (`ndim not in (2, 3)`).

---

### M4: MLX Frontend Microscaling Support & Parity Verification

- Extend `_prepare_quantized_leaf()` in `inferref/frontend/mlx/hierarchical.py` to handle `mode in ("mxfp4", "mxfp8", "nvfp4")` alongside `mode == "affine"`:
  - Expect `(weight, scales)` without requiring `biases`.
  - Detect optional `global_scale` attribute on `nvfp4` modules if present.
  - Attach the corresponding `mlx-mxfp4/v1`, `mlx-mxfp8/v1`, or `mlx-nvfp4/v1` `QuantizationSpec` automatically for both `QuantizedLinear` (2D) and `QuantizedSwitchLinear` (3D).

---

## 4. Verification & Test Matrix

| Layer | Test File | Key Assertions |
|---|---|---|
| **M1 Python ABI & Math** | `tests/test_quantization_mlx_microscaling.py` | E2M1 LUT exactness (all 16 codes including `-0.0`), E8M0 decoding including **`e == 0 -> 2^-127`** and **`e == 255` fail-closed**, FP8 E4M3 NaN fail-closed, `global_scale_value_id` serialization only on `mlx-nvfp4/v1`, all 6 Microscaling linear contracts |
| **M1 C++ Parity** | `cpp/tests/` | Bit-exact `DequantizeInputToFloat32` vs Python for `mlx-mxfp4/v1`, `mlx-mxfp8/v1`, `mlx-nvfp4/v1` (with & without `global_scale`), plus C++ rejection of E8M0 `0xFF`, E4M3 NaN, and `e == 0` exact $2^{-127}$ verification |
| **M2 Importer** | `tests/test_importer_mlx.py` | 2-tuple `(weight, scales)` import for `mxfp4`/`mxfp8`/`nvfp4`, safetensors import with unselected dtypes, fail-closed on missing scales or unexpected `global_scale` on `mxfp4`/`mxfp8` |
| **M3 MoE SwitchLinear** | `tests/test_mlx_moe.py` | `switch_linear_mlx_reference` sparse active-expert dequantization, out-of-range index fail-closed, fake-MLX `QuantizedSwitchLinear` tracing preserves `(x, indices, weight)` with 3D `QuantizationSpec` (`axis=2`), unknown multi-input quantized module still fails closed |
| **M4 Real MLX Integration** | `tests/test_frontend_mlx_integration.py` (`@pytest.mark.mlx`) | On Windows `mlx-cpu` / Linux / macOS: live `mx.quantize(..., mode=m)` → `import_mlx_microscaling_weight` → `dequantize` matches `mx.dequantize` **bit-for-bit** for `mxfp4`, `mxfp8`, `nvfp4` (with & without `global_scale`), plus live `QuantizedSwitchLinear` / `mx.gather_qmm` parity |

---

## 5. Agent Dispatch Briefs (Parallel-Friendly Execution Plan)

- **Brief A — M1 Microscaling ABI, Contracts & C++ Parity (Run First)**:
  - `inferref/quantization/spec.py`, `reference.py`, `artifacts.py`, `inferref/contracts/builtin.py`, `cpp/include/inferref/quantization.hpp`, `tests/test_quantization_mlx_microscaling.py`, `cpp/tests/`.
- **Brief B — M2 Offline Microscaling Importer (Depends on A)**:
  - `inferref/quantization/importers/mlx.py`, `inferref/quantization/__init__.py`, `tests/test_importer_mlx.py`.
- **Brief C — M3 MoE `QuantizedSwitchLinear` (Depends on A; Parallel with B)**:
  - `inferref/quantization/reference.py`, `inferref/contracts/builtin.py`, `inferref/frontend/mlx/hierarchical.py`, `tests/test_mlx_moe.py`.
- **Brief D — M4 Frontend Microscaling Wiring, Real-MLX Integration & `0.15.0` Release (Depends on A–C)**:
  - `inferref/frontend/mlx/hierarchical.py`, `tests/test_frontend_mlx_integration.py`, `pyproject.toml`, `inferref/ir/version.py`, `CHANGELOG.md`, `README.md`, `docs/index.md`.

---

## 6. Release Checklist (`0.15.0`)

1. Bump version to `0.15.0` in `pyproject.toml` and `inferref/ir/version.py`.
2. Update `CHANGELOG.md`, `README.md` (absolute GitHub URLs), and `docs/index.md` / MLX contract docs.
3. Run `ruff check`, full `pytest` suite (including `@pytest.mark.mlx` on Windows `mlx-cpu`), and C++ unit tests.