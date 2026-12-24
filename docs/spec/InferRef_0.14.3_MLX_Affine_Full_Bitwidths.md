# InferRef 0.14.3 Specification — Complete MLX Affine Bit-Widths (2 / 3 / 5 / 6-bit)

- **Status**: Draft Specification (Target Release: `0.14.3`)
- **Baseline**: InferRef `0.14.2` (supports `mlx-affine-uint4/v1` and `mlx-affine-uint8/v1`)
- **Scope**: Extend the MLX Affine quantization family across Python core, C++ header-only runtime, offline importer, built-in contracts, and `inferref[mlx]` frontend to cover all MLX `affine` bit-widths (`2, 3, 4, 5, 6, 8`-bit) with **zero wire format changes**.
- **Explicit Non-Goals (Deferred to `0.15.0`)**: Microscaling float formats (`mxfp4`, `mxfp8`, `nvfp4`) and MoE multi-input ops (`QuantizedSwitchLinear` / `QuantizedGatherMM`).

---

## 1. Hard Invariants & Wire Strategy

1. **Zero Wire Dtype / Version Bump**:
   - Do **not** bump `FORMAT_VERSION`, `QUANTIZED_FORMAT_VERSION`, `QUANTIZED_TESTCASE_VERSION`, or `PACKED_TENSOR_FORMAT_VERSION`.
   - Do **not** add non-power-of-two packed wire dtypes (`uint3`, `uint5`, `uint6`) to `inferref/ir/dtypes.py` or `cpp/include/inferref/irtensor.hpp`.
2. **Storage Dtype Mapping**:
   | Scheme | Bits | `storage_dtype` | Wire Code | Code Range Check (Fail-Closed) |
   |---|---|---|---|---|
   | `mlx-affine-uint2/v1` | `2` | `uint2` | `21` (packed, already frozen) | `0 <= q <= 3` (enforced by `uint2` codec) |
   | `mlx-affine-uint3/v1` | `3` | `uint8` | `6` | `0 <= q <= 7` (reject any `q > 7`) |
   | `mlx-affine-uint4/v1` | `4` | `uint4` | `19` (existing) | `0 <= q <= 15` |
   | `mlx-affine-uint5/v1` | `5` | `uint8` | `6` | `0 <= q <= 31` (reject any `q > 31`) |
   | `mlx-affine-uint6/v1` | `6` | `uint8` | `6` | `0 <= q <= 63` (reject any `q > 63`) |
   | `mlx-affine-uint8/v1` | `8` | `uint8` | `6` (existing) | `0 <= q <= 255` |
3. **Fail-Closed Validation**:
   - Both Python (`reference.py`, `spec.py`) and C++ (`quantization.hpp`) MUST reject any `uint8` code exceeding `2^bits - 1` for `mlx-affine-uint{3,5,6}/v1` (e.g., value `8` in `mlx-affine-uint3/v1` raises `QuantizationError` / throws in C++).
   - Continue enforcing `group_size in {32, 64, 128}`, `logical_shape[axis] % group_size == 0`, `bias_value_id` present and distinct from `scale_value_id`, and `zero_point_value_id is None`.

---

## 2. Detailed Changes by Module

### 2.1 `QuantizationSpec` (`inferref/quantization/spec.py`)
- Expand `MLX_AFFINE_SCHEMES`:
  ```python
  MLX_AFFINE_SCHEMES: dict[str, str] = {
      "mlx-affine-uint2/v1": "uint2",
      "mlx-affine-uint3/v1": "uint8",
      "mlx-affine-uint4/v1": "uint4",
      "mlx-affine-uint5/v1": "uint8",
      "mlx-affine-uint6/v1": "uint8",
      "mlx-affine-uint8/v1": "uint8",
  }
  MLX_AFFINE_BITS: dict[str, int] = {
      "mlx-affine-uint2/v1": 2,
      "mlx-affine-uint3/v1": 3,
      "mlx-affine-uint4/v1": 4,
      "mlx-affine-uint5/v1": 5,
      "mlx-affine-uint6/v1": 6,
      "mlx-affine-uint8/v1": 8,
  }
  ```
- Keep all existing `QuantizationSpec.__post_init__` invariants identical across all 6 schemes.

### 2.2 Python Reference (`inferref/quantization/reference.py` & `inferref/quantization/__init__.py`)
- In `dequantize_mlx_affine()`:
  - Unpack `uint2` / `uint4` via existing packed tensor codec; read `uint8` directly for `3 / 5 / 6 / 8`-bit.
  - For `bits in {3, 5, 6}`, validate `np.all(codes <= (1 << bits) - 1)` before casting to `float32` (fail-closed with `QuantizationError`).
  - Keep exact math: `float32(q) * float32(scale) + float32(bias)`.
- Add reference linear helpers (plus consistent `linear_mlx_affine_*_reference` aliases, matching `0.14.2`):
  - `mlx_affine_linear_w2a16` / `mlx_affine_linear_w2a16_bf16` (and `linear_mlx_affine_w2a16{,_bf16}_reference`)
  - `mlx_affine_linear_w3a16` / `mlx_affine_linear_w3a16_bf16` (and `linear_mlx_affine_w3a16{,_bf16}_reference`)
  - `mlx_affine_linear_w5a16` / `mlx_affine_linear_w5a16_bf16` (and `linear_mlx_affine_w5a16{,_bf16}_reference`)
  - `mlx_affine_linear_w6a16` / `mlx_affine_linear_w6a16_bf16` (and `linear_mlx_affine_w6a16{,_bf16}_reference`)
- Lazy-export all new helpers/aliases in `inferref/quantization/__init__.py`.

### 2.3 Built-in Contracts & Capabilities (`inferref/contracts/builtin.py`, `inferref/quantization/artifacts.py`)
- Add 8 built-in linear contracts mirroring the existing `w4`/`w8` contracts:
  - `linear/mlx-affine-w2a16/v1`, `linear/mlx-affine-w2a16-bf16/v1`
  - `linear/mlx-affine-w3a16/v1`, `linear/mlx-affine-w3a16-bf16/v1`
  - `linear/mlx-affine-w5a16/v1`, `linear/mlx-affine-w5a16-bf16/v1`
  - `linear/mlx-affine-w6a16/v1`, `linear/mlx-affine-w6a16-bf16/v1`
- Ensure `feature(spec)` in `inferref/quantization/artifacts.py` plus
  `QUANTIZATION_FEATURES` and contract `features` expose both
  `"quantization/mlx-affine/v1"` and the granular scheme token
  `"quantization/mlx-affine-uint{2,3,4,5,6,8}/v1/per_group"`.

### 2.4 C++ Header-Only Parity (`cpp/include/inferref/quantization.hpp`)
- Extend `QuantizationSpec::IsMlxAffine()` and `ParseQuantizationSpec()` to accept `mlx-affine-uint{2,3,4,5,6,8}/v1` with the storage dtype table from Section 1.
- Add `MlxAffineMaxCode(scheme)` (`3, 7, 15, 31, 63, 255`).
- In `DequantizeInputToFloat32()`:
  - Support `uint2` decoding (via existing `DecodeCodes` / `irtensor.hpp` `uint2` unpacker, verifying tail-mask invariant).
  - For `mlx-affine-uint{3,5,6}/v1`, check every `uint8` code satisfies `code <= max_code` (throw `std::invalid_argument` / `QuantizationError` on out-of-range code).
  - Compute `static_cast<float>(code) * scale[param_idx] + bias[param_idx]` with `RequireFiniteResult`.

### 2.5 Offline MLX Importer (`inferref/quantization/importers/mlx.py`)
- **MLX Bit-Packing Layout for `bits in {2, 3, 4, 5, 6, 8}`**:
  - `packed_u32` has `dtype = uint32` and shape `(..., packed_last)` where `(packed_last * 32) % bits == 0` and `in_features = (packed_last * 32) // bits`.
  - **Power-of-two widths (`bits in {2, 4, 8}`)**: `pack_factor = 32 // bits` (`16 / 8 / 4` elements per `uint32`), LSB-first within each `uint32`.
  - **Non-power-of-two widths (`bits in {3, 5, 6}`)**: contiguous **LSB-first bit stream** packed into little-endian `uint32` words (equivalently, viewing each row's `packed_u32` as little-endian bytes `<u4 -> u1`):
    - `bits == 3`: every **3 bytes** (24 bits) decode to **8** unsigned 3-bit values via `val24 = b0 | (b1 << 8) | (b2 << 16)`, `q[i] = (val24 >> (3 * i)) & 0x7` for `i = 0..7`.
    - `bits == 5`: every **5 bytes** (40 bits) decode to **8** unsigned 5-bit values via `val40 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24) | (b4 << 32)` (in `uint64`), `q[i] = (val40 >> (5 * i)) & 0x1F` for `i = 0..7`.
    - `bits == 6`: every **3 bytes** (24 bits) decode to **4** unsigned 6-bit values via `val24 = b0 | (b1 << 8) | (b2 << 16)`, `q[i] = (val24 >> (6 * i)) & 0x3F` for `i = 0..3`.
- **Low-Peak Chunked Unpacking**:
  - Keep the bounded-memory chunked pre-allocation pattern from `0.14.2` for all widths `{2, 3, 4, 5, 6, 8}` so unpacking large weights never spikes RAM.
- **Bit/Group Inference & Fail-Closed Rules**:
  - Update `unpack_mlx_uint32_weight(..., bits=...)` to accept `bits in {2, 3, 4, 5, 6, 8}` and reject `1`, `7`, or any other value with `QuantizationError`.
  - Validate `(packed_u32.shape[-1] * 32) % bits == 0` (fail-closed if misaligned).
  - Update `import_mlx_affine_weight` and `import_mlx_affine_linear_testcase` to infer/validate `(bits, group_size)` across `{2, 3, 4, 5, 6, 8} × {32, 64, 128}` (still failing closed when omitted `bits`/`group_size` is ambiguous: ambiguity occurs when two candidate pairs have the same `bits * group_size` product, so the same packed word count and scale column count match both, e.g., `(bits=3, group_size=64)` vs `(bits=6, group_size=32)`, or `(bits=2, group_size=64)` vs `(bits=4, group_size=32)`—explicit `bits` or `group_size` resolves it!).
  - Preserve native `float16` / `bfloat16` / `float32` `scales` & `biases` wire dtypes as established in `0.14.2`.

### 2.6 MLX Frontend (`inferref/frontend/mlx/hierarchical.py`)
- Extend `_prepare_quantized_leaf()` to accept `bits in {2, 3, 4, 5, 6, 8}` for `mode == "affine"`, mapping directly to `mlx-affine-uint{bits}/v1` (`uint2` packed for 2-bit, `uint4` packed for 4-bit, `uint8` for `3/5/6/8`-bit).
- Keep the `0.14.2` fail-closed guard for multi-input / non-2D MoE quantized modules intact.

---

## 3. Verification & Test Matrix

| Layer | Test File | Key Assertions |
|---|---|---|
| **M1 Python ABI & Contracts** | `tests/test_quantization_mlx_affine.py` | All 6 schemes (`2/3/4/5/6/8-bit`) round-trip JSON & `v0.4 TestCase`; fail-closed on `q > 7` (3-bit), `q > 31` (5-bit), `q > 63` (6-bit); all 12 `linear/mlx-affine-w{2,3,4,5,6,8}a16{,-bf16}/v1` contracts + aliases |
| **M1 C++ Parity** | `cpp/tests/` | Bit-exact `DequantizeInputToFloat32` vs Python `dequantize_mlx_affine` across all 6 bit-widths (`uint2`, `uint4`, `uint8`), plus C++ rejection of out-of-range codes for `3/5/6-bit` |
| **M2 Importer** | `tests/test_importer_mlx.py` | Vectorized chunked LSB-first unpacking for `2/3/5/6-bit` (including non-chunk-multiple shapes), ambiguous `(bits, group_size)` fail-closed test (e.g. `3-bit g64` vs `6-bit g32`), `v0.4 TestCase` export preserving `fp16`/`bf16` scales & biases |
| **M3 Frontend (Mock + Real MLX)** | `tests/test_frontend_mlx_unit.py`, `tests/test_frontend_mlx_integration.py` | Fake-MLX tracing of `2/3/5/6-bit` `QuantizedLinear`; **`@pytest.mark.mlx` real-MLX parity test** on Windows `mlx-cpu` verifying `mx.quantize(..., bits=b, group_size=g, mode="affine")` → `import_mlx_affine_weight` → `dequantize_mlx_affine` matches `mx.dequantize` **bit-for-bit** for every `(b, g) ∈ {2, 3, 5, 6} × {32, 64, 128}` |

---

## 4. Release Checklist (`0.14.3`)

1. Bump version to `0.14.3` in `pyproject.toml` and `inferref/ir/version.py`.
2. Update `CHANGELOG.md`, `README.md` (absolute GitHub URLs), and `docs/index.md` / MLX contract docs to reflect full MLX Affine `2/3/4/5/6/8-bit` support.
3. Run `ruff check`, full `pytest` suite (including `@pytest.mark.mlx` on Windows `mlx-cpu`), and C++ unit tests.