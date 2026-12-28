# InferRef 0.14 MLX Affine & Evaluation MCP Contract Freeze

- Status: frozen 2026-12-19 for the `0.14.0` implementation wave;
  0.14.2 patch amendments and 0.14.3 full-bit-width amendments are marked
  inline (with 0.14.3 additions called out explicitly) and in §12
- Parent scope: [InferRef_0.14_MLX_Quantization_and_Frontend.md](InferRef_0.14_MLX_Quantization_and_Frontend.md)
- Baseline: `0.13.2` (`3309b11` / release commit `3172d16`)
- Rule: any change to a wire field, validation rule, helper name or audit
  transition below requires updating this document before code lands.

## 1. Hard invariants

1. Core (`ir`, `tensor`, `quantization`, `contracts`, `testcase`, `alignment`,
   `cli`, `agent`) remains zero-torch and zero-mlx. Only `numpy>=1.24` is a
   runtime dependency.
2. Do not bump `FORMAT_VERSION`, `QUANTIZED_FORMAT_VERSION`,
   `QUANTIZED_TESTCASE_VERSION`, `PACKED_TENSOR_FORMAT_VERSION`,
   `ENGINE_ADAPTER_VERSION`, `EVALUATION_VERSION` or `ATTESTATION_VERSION`.
3. Reuse existing wire dtypes: `uint2` (21, packed, already frozen), `uint4`
   (19, packed 2/byte) and `uint8` (6); no new `.irtensor` codes (0.14.3 adds
   no `uint3`/`uint5`/`uint6` wire dtypes).
4. Existing `0.13.x` traces, testcases, adapters, alignment sessions,
   evaluation reports and C++ consumers stay readable and byte-compatible
   (non-MLX `QuantizationSpec.to_dict()` output must not change).
5. Unknown modes, unsupported bit widths, missing biases, mixed
   `bias_value_id`/`zero_point_value_id`, bad shapes and non-finite values fail
   closed with `QuantizationError`.

## 2. D1 — `QuantizationSpec` MLX affine descriptor

File: `inferref/quantization/spec.py`

- Add `MLX_AFFINE_SCHEMES` mapping each MLX affine scheme to its storage dtype
  (0.14.0 added uint4/uint8; 0.14.3 extends to all six MLX affine widths):

  | Scheme | Bits | `storage_dtype` | Wire code |
  | --- | --- | --- | --- |
  | `mlx-affine-uint2/v1` | 2 | `uint2` | 21 (packed, frozen) |
  | `mlx-affine-uint3/v1` | 3 | `uint8` | 6 |
  | `mlx-affine-uint4/v1` | 4 | `uint4` | 19 (packed) |
  | `mlx-affine-uint5/v1` | 5 | `uint8` | 6 |
  | `mlx-affine-uint6/v1` | 6 | `uint8` | 6 |
  | `mlx-affine-uint8/v1` | 8 | `uint8` | 6 |

  Add `MLX_AFFINE_BITS = {"mlx-affine-uint2/v1": 2, "mlx-affine-uint3/v1": 3,
  "mlx-affine-uint4/v1": 4, "mlx-affine-uint5/v1": 5,
  "mlx-affine-uint6/v1": 6, "mlx-affine-uint8/v1": 8}` (0.14.3).
- Add dataclass field `bias_value_id: int | None = None` (after
  `zero_point_value_id` in field order; keyword-only dataclass already).
- Validation for `scheme in MLX_AFFINE_SCHEMES`:
  - `storage_dtype == MLX_AFFINE_SCHEMES[scheme]`.
  - `compute_dtype == "float32"`, `rounding == "nearest_even"`,
    `saturation == "clamp"`.
  - `granularity == "per_group"`.
  - `axis` is a non-negative integer (`type(axis) is int`) less than
    `len(logical_shape)`; negative axes are rejected, matching existing
    non-MLX `QuantizationSpec` convention (callers normalize `-1` to `rank-1`).
  - `group_size in {32, 64, 128}`.
  - `logical_shape` dimensions are non-negative integers; `logical_shape[axis] >= 1`
    and `logical_shape[axis] % group_size == 0` (MLX `mx.quantize` requires
    exact divisibility; partial final groups are rejected).
  - `scale_value_id` is a valid non-negative integer; `bias_value_id` is a
    valid non-negative integer and `bias_value_id != scale_value_id`.
  - `zero_point_value_id is None`, `codebook_value_id is None`,
    `codebook is None`, `block_shape is None`.
- For all non-MLX schemes, `bias_value_id` must be `None` (any integer raises
  `QuantizationError`; non-integer/`None` handling follows existing field
  validation).
- `parameter_shape` for MLX affine: logical shape with `axis` replaced by
  `logical_shape[axis] // group_size` (exact divisibility already enforced).
- `code_range` (0.14.3): for every MLX affine scheme return
  `(0, (1 << MLX_AFFINE_BITS[scheme]) - 1)`, so `uint8` storage for
  `mlx-affine-uint{3,5,6}/v1` fails closed above `7`/`31`/`63`. This is the
  single source of truth for code-range validation; Python and C++ must agree
  with it.
- `dependencies` returns `(scale_value_id, bias_value_id)` for MLX affine;
  unchanged for every other scheme.
- `zero_point_dtype` / `codebook_length` remain inapplicable (never consulted
  for MLX affine).
- Serialization:
  - `to_dict()` emits `"bias_value_id": self.bias_value_id` **only when
    `self.bias_value_id is not None`**. All non-MLX payloads stay
    byte-for-byte identical to 0.13.x.
  - `from_dict()` expected-key set: for MLX schemes add `"bias_value_id"`
    (required; `None` is rejected by `__post_init__`). For non-MLX schemes,
    `"bias_value_id"` is an unknown field and fails closed. `zero_point_value_id`
    remains a required key in all schemes (null for MLX).

## 3. D2 — Parameter tensor representation and registry validation

Files: `inferref/quantization/reference.py`, `inferref/quantization/artifacts.py`

- Trace/testcase parameter records for MLX affine:
  - scale and bias are unquantized tensor values with dtype in
    `{"float32", "float16", "bfloat16"}`. `bfloat16` uses the existing uint16
    wire carrier (`TensorValueRecord.dtype == "bfloat16"`, numpy data dtype
    `<u2`).
  - both must have `shape == spec.parameter_shape` and be finite at reference
    evaluation time. Positivity is **not** required for MLX affine scale
    (dequantization is general `q * scale + bias`); `scale_value_id` and
    `bias_value_id` may use different dtypes.
- `artifacts.validate_registry`: for MLX affine quantized values, both
  parameter records must have dtype in the allowed set above and shape
  `spec.parameter_shape`; the existing float32/zero-point/codebook checks stay
  unchanged for non-MLX schemes.
- `ImportedQuantization.parameters` (offline importer result): since 0.14.2
  MLX scale/bias parameters preserve their native wire dtype (`float32`,
  `float16`, or `bfloat16` via the `uint16` carrier) as owned writable arrays.
  Validation decodes them to `float32` to reject NaN/Inf, and
  `dequantize_mlx_affine`/`mlx_affine_linear_w{2,3,4,5,6,8}a16{,_bf16}` accept
  all three dtypes and produce bit-identical `float32` results. (0.14.0/0.14.1
  upcast MLX importer parameters to `float32`; 0.14.3 extends the helpers to all
  six bit widths.)

## 4. D3 — Reference arithmetic and helper names

File: `inferref/quantization/reference.py`

- Add `dequantize_mlx_affine(codes, spec, *, values) -> np.ndarray` and route
  it from `dequantize(...)` and `validate_parameters(...)` when
  `spec.scheme in MLX_AFFINE_SCHEMES`.
- Decode `codes` with the existing `_tensor(codes, spec.storage_dtype,
  spec.logical_shape, "codes")` check (logical uint8 carrier, codes in
  `spec.code_range`). Since 0.14.3 the scheme-aware `spec.code_range` is the
  single source of truth: `uint2`/`uint4` storage enforces `0..3`/`0..15` and
  `uint8` storage for `uint{3,5,6}` enforces `0..7`/`0..31`/`0..63`; there is
  no separate duplicate clamp in `reference.py`.
- Decode scale and bias from `values[scale_value_id]` / `values[bias_value_id]`:
  - `float32`: as-is; `float16`: `astype(np.float32)`; `bfloat16`:
    `bfloat16_bytes_to_float32` (data carrier must be `<u2`).
  - reject missing IDs, wrong dtype/shape, non-finite values.
  - expand per-group along `axis` using the existing `_expand` indexing
    convention.
  - compute `np.asarray(q.astype(np.float32) * scale + bias, dtype=np.float32)`
    under `np.errstate(over="raise", invalid="raise", under="ignore")`; reject
    overflow/non-finite results.
- `quantize_affine` is not defined for MLX affine and must raise
  `QuantizationError` if called with an MLX scheme.
- Reference linear helpers (exact names; 0.14.0 added w4/w8, 0.14.3 adds
  w2/w3/w5/w6):
  - `mlx_affine_linear_w2a16`, `mlx_affine_linear_w3a16`,
    `mlx_affine_linear_w4a16`, `mlx_affine_linear_w5a16`,
    `mlx_affine_linear_w6a16`, `mlx_affine_linear_w8a16`
    `(x, weight_q, spec, *, values)` -> float16 output.
  - `mlx_affine_linear_w2a16_bf16`, `mlx_affine_linear_w3a16_bf16`,
    `mlx_affine_linear_w4a16_bf16`, `mlx_affine_linear_w5a16_bf16`,
    `mlx_affine_linear_w6a16_bf16`, `mlx_affine_linear_w8a16_bf16`
    `(x, weight_q, spec, *, values)` -> bfloat16 uint16 carrier output.
  - Each requires the matching MLX scheme (`mlx-affine-uint{2,3,4,5,6,8}/v1`),
    rank-2 weight, activation dtype float16/bfloat16, float32 dequant/matmul,
    and exactly one nearest-even round back to the output dtype (reusing the
    existing `_linear_reduced_precision` semantics; reject bfloat16 overflow to
    inf).
- Export the reference helpers lazily from `inferref.quantization`
  (`__getattr__` + `__all__`); keep `import inferref.quantization` stdlib-only.
- Since 0.14.2, also export consistent `linear_<scheme>_reference` aliases for
  all twelve helpers (`linear_mlx_affine_w{2,3,4,5,6,8}a16_reference` and
  `linear_mlx_affine_w{2,3,4,5,6,8}a16_bf16_reference`) bound to the exact same
  callables; the original names stay unchanged.

## 5. D4 — Built-in contracts

File: `inferref/contracts/builtin.py`

Add twelve contracts with `inputs=("x", "weight")`, `outputs=("y",)` (0.14.0
added the four w4/w8 contracts; 0.14.3 adds the eight w2/w3/w5/w6 contracts):

| Contract ID | x / y dtype | weight scheme | weight storage |
| --- | --- | --- | --- |
| `linear/mlx-affine-w2a16/v1` | `float16` | `mlx-affine-uint2/v1` | `uint2` |
| `linear/mlx-affine-w2a16-bf16/v1` | `bfloat16` | `mlx-affine-uint2/v1` | `uint2` |
| `linear/mlx-affine-w3a16/v1` | `float16` | `mlx-affine-uint3/v1` | `uint8` |
| `linear/mlx-affine-w3a16-bf16/v1` | `bfloat16` | `mlx-affine-uint3/v1` | `uint8` |
| `linear/mlx-affine-w4a16/v1` | `float16` | `mlx-affine-uint4/v1` | `uint4` |
| `linear/mlx-affine-w4a16-bf16/v1` | `bfloat16` | `mlx-affine-uint4/v1` | `uint4` |
| `linear/mlx-affine-w5a16/v1` | `float16` | `mlx-affine-uint5/v1` | `uint8` |
| `linear/mlx-affine-w5a16-bf16/v1` | `bfloat16` | `mlx-affine-uint5/v1` | `uint8` |
| `linear/mlx-affine-w6a16/v1` | `float16` | `mlx-affine-uint6/v1` | `uint8` |
| `linear/mlx-affine-w6a16-bf16/v1` | `bfloat16` | `mlx-affine-uint6/v1` | `uint8` |
| `linear/mlx-affine-w8a16/v1` | `float16` | `mlx-affine-uint8/v1` | `uint8` |
| `linear/mlx-affine-w8a16-bf16/v1` | `bfloat16` | `mlx-affine-uint8/v1` | `uint8` |

Validation rules (shared helpers):

- `x` ordinary (unquantized) activation with rank >= 1 and the contract dtype.
- `weight` ordinary storage record carrying a valid MLX affine descriptor with
  the exact scheme/storage dtype, rank 2 `[out_features, in_features]`, and
  weight record dtype == storage dtype.
- if `x` has a known shape, `x[-1] == in_features`.
- `y` ordinary unquantized with the contract dtype; `y` shape == `x` shape with
  last dimension replaced by `out_features` (leading batch dimensions allowed).
- Descriptor validation itself (bias/zero-point exclusivity, group_size,
  divisibility, dtype rules) is delegated to `QuantizationSpec.from_dict`.

## 6. D5 — Capability tokens

File: `inferref/quantization/artifacts.py`

- `QUANTIZATION_FEATURES` adds (0.14.3 extends the per-group tokens to all
  six schemes):
  - `quantization/mlx-affine-uint2/v1/per_group`
  - `quantization/mlx-affine-uint3/v1/per_group`
  - `quantization/mlx-affine-uint4/v1/per_group`
  - `quantization/mlx-affine-uint5/v1/per_group`
  - `quantization/mlx-affine-uint6/v1/per_group`
  - `quantization/mlx-affine-uint8/v1/per_group`
  - umbrella `quantization/mlx-affine/v1`
- `feature(spec)` returns `quantization/{scheme}/per_group` for MLX schemes
  (existing generic formula).
- Contract requirements for the twelve MLX contracts include the matching
  `quantization/mlx-affine-*/v1/per_group` token (derived through the existing
  descriptor-to-requirements path; verify in `tests/core/test_quantization_artifacts.py`
  and contract requirement tests).

## 7. D6 — C++ header-only parity

File: `cpp/include/inferref/quantization.hpp`

- `QuantizationSpec` adds `bool has_bias = false;` and
  `std::int64_t bias_value_id = -1;`.
- `IsMlxAffine()` true for all six schemes `mlx-affine-uint{2,3,4,5,6,8}/v1`
  (0.14.3 extends the 0.14.0 uint4/uint8 pair); add
  `MlxAffineMaxCode(scheme)` returning `3/7/15/31/63/255` and throwing for
  non-MLX schemes (0.14.3).
- `ParameterValueIds()` returns `{scale_value_id, bias_value_id}` for MLX
  affine (scale then bias), unchanged otherwise.
- `operator==` compares `has_bias`/`bias_value_id`.
- `ParseQuantizationSpec`:
  - allowed JSON keys include `"bias_value_id"` only for MLX schemes; non-MLX
    payloads with `bias_value_id` fail closed.
  - validate: MLX scheme/storage dtype pair (uint2 packed for 2-bit, uint4
    packed for 4-bit, uint8 for 3/5/6/8-bit; 0.14.3 extends the 0.14.0 table),
    compute/rounding/saturation, per_group only, group_size in {32, 64, 128},
    axis in range, `logical_shape[axis] % group_size == 0`, `bias_value_id >= 0`,
    `bias_value_id != scale_value_id`, zero point/codebook/block_shape absent.
  - `CodeRange()` is scheme-aware for MLX affine: `{0, MlxAffineMaxCode(scheme)}`
    (0.14.3).
- `DequantizeInputToFloat32` MLX branch:
  - unpack `uint2` / `uint4` (low bits first, existing tail-mask check) or read
    `uint8` codes (for 3/5/6/8-bit) to float; 0.14.3 adds packed `uint2` and
    `uint8`-storage handling for 3/5/6-bit schemes;
  - reject every code outside the scheme-aware `CodeRange()` (so uint8 codes
    above 7/31/63 fail closed for uint3/uint5/uint6);
  - read scale/bias via `IRTensor::AsFloat32()` (supports float32/float16/
    bfloat16) at parameter shape;
  - compute `static_cast<float>(q) * scale_f32 + bias_f32` per element in
    float32; reject non-finite parameter/output values with
    `QuantizationError`.
- Goldens: extend `scripts/generate_cpp_golden.py` `QuantizationCase` list with
  MLX affine cases covering all six schemes `uint2`/`uint3`/`uint4`/`uint5`/
  `uint6`/`uint8` (0.14.3 adds the 2/3/5/6-bit cases), `group_size in
  {32, 64, 128}` and scale/bias dtypes `{float32, float16, bfloat16}` (at least
  one case per dtype and a representative full cross), regenerate
  `tests/fixtures/cpp_quantization_goldens/`, and extend
  `cpp/examples/quantization_selftest/main.cpp` golden comparison plus
  descriptor negative tests (0.14.3 adds `MlxAffineMaxCode`, uint3/5/6
  positives, and wrong-storage negatives for uint5/uint6). Python golden
  generation must call the Python reference; C++ must be bit-exact float32.
- `cpp/include/inferref/testcase.hpp`: add a narrow MLX affine branch in
  `Testcase::Load` dependency validation accepting dtype
  `{float32, float16, bfloat16}` and shape `spec.ParameterShape()` for both
  scale and bias, using `spec.ParameterValueIds()`/`Dependencies()` so bias is
  loaded; non-MLX parameter validation stays unchanged.

## 8. D7 — Offline MLX importer

Files: `inferref/quantization/importers/mlx.py`, `importers/__init__.py`,
`quantization/__init__.py`

- `unpack_mlx_uint32_weight(packed_u32, *, bits) -> np.ndarray`:
  - input must be a `uint32` numpy array with rank >= 1; since 0.14.3
    `bits in (2, 3, 4, 5, 6, 8)` (0.14.0/0.14.2 allowed only 4/8; reject 1, 7,
    or any other value with `QuantizationError`).
  - reject `(packed_last * 32) % bits != 0` (misaligned packed rows fail
    closed).
  - Power-of-two widths (`bits in {2, 4, 8}`): LSB-first, code `i` of each word
    is `(word >> (bits*i)) & mask` (`pack_factor = 32 // bits`: 16 for 2-bit, 8
    for 4-bit, 4 for 8-bit).
  - Non-power-of-two widths (`bits in {3, 5, 6}`, added 0.14.3): contiguous
    little-endian LSB-first bit stream across each row's words: 3 bytes -> eight
    3-bit codes (`val24 = b0 | b1<<8 | b2<<16`), 5 bytes -> eight 5-bit codes
    (`val40` in uint64), 3 bytes -> four 6-bit codes.
  - output `uint8` shape `(..., codes_per_row)`; values in `[0, 2**bits - 1]`.
    Never mutate input.
  - Since 0.14.2 the output is pre-allocated and unpacked in bounded-memory
    chunks (`_UNPACK_CHUNK_BYTES = 16 MiB`) so large packed weights do not
    materialize `8x` temporary `uint32` intermediates; 0.14.3 applies this to
    all six widths; results are bit-identical to the naive formula for
    1D/2D/3D shapes, including partial final chunks.
- `import_mlx_affine_weight(weight, scales, biases, *, bits=None, group_size=None, mode="affine") -> ImportedQuantization`:
  - `mode` must be exactly `"affine"`; reject `mxfp4`, `nvfp4`, `mxfp8`, etc.
  - `weight` uint32 rank >= 2; `scales` and `biases` numpy arrays with equal
    shape, dtype in `{float32, float16, uint16}` where `uint16` is the
    bfloat16 carrier. Since 0.14.2 both preserve their native wire dtype as
    owned copies; they are decoded to `float32` only to validate finiteness
    (NaN/Inf fail closed). Missing `biases`/`scales` fails closed.
  - Inference when `bits`/`group_size` omitted: try `bits in {2, 3, 4, 5, 6, 8}`
    (0.14.3 extends the 0.14.0 4/8 set), derive
    `in_features = packed_last * 32 // bits`, require
    `scales_last * group_size == in_features` with `group_size in {32, 64, 128}`
    and `scales.shape[:-1] == unpacked.shape[:-1]`; exactly one valid
    combination is required, otherwise fail closed as ambiguous/unsupported.
    Explicit `bits`/`group_size` must agree with the derived values and
    `group_size in {32, 64, 128}`. Because 0.14.3 inference spans six bit
    widths, omitting both `bits` and `group_size` is ambiguous whenever two
    candidate pairs share the same `bits * group_size` product (for example
    4-bit/32 vs 2-bit/64, 4-bit/64 vs 8-bit/32, or 3-bit/64 vs 6-bit/32); the
    error lists the candidates and asks for explicit `bits`/`group_size`.
    In-repo callers pass explicit `bits`/`group_size`.
  - `logical_shape = unpacked.shape`; `axis = len(shape) - 1` (normalized
    non-negative); descriptor uses `scale_value_id` / `bias_value_id` provided
    by the caller (same convention as AWQ/GPTQ importers: explicit IDs passed
    to the importer).
  - Return `_finalize(spec, unpacked_codes, {scale_id: scales_checked, bias_id: biases_checked})`
    with the validated native-dtype parameter copies.
  - Extend `_finalize` in `importers/__init__.py` to recognize
    `bias_value_id` for MLX affine: allowed dtypes `float32`/`float16`/
    `uint16` (bfloat16 carrier) for both scale and bias, shape
    `spec.parameter_shape`, finite after decoding; existing
    zero_point/codebook/scale rules unchanged. Reject unknown dependency roles.
- `.safetensors` support without a mandatory dependency: implement a minimal
  numpy/stdlib reader for local `.safetensors` files. Since 0.14.2 header
  offsets, exact byte lengths and non-overlap are validated for every standard
  safetensors dtype (`BOOL`, `U8`, `I8`, `F8_E5M2`, `F8_E4M3`, `I16`, `U16`,
  `F16`, `BF16`, `I32`, `U32`, `F32`, `I64`, `U64`, `F64`) using
  `_SAFETENSORS_ITEMSIZE`, while the supported selected dtypes remain `F32`,
  `F16`, `BF16` (uint16 carrier), `U32`, `U8`, `I32`. Unselected tensors may
  use any standard dtype; selecting an unsupported dtype fails closed with
  `QuantizationError`. Returned arrays are owned writable copies
  (`np.frombuffer(...).reshape(shape).copy()`). Reject duplicate/missing keys
  and corrupt offsets. If the optional `safetensors` package is installed it
  may be used instead, but core tests run without it.
- `import_mlx_affine_linear_testcase(...) -> ExtractedTestcase`:
  - accepts either raw numpy arrays `(x, weight, scales, biases)` or a
    `.safetensors` path + layer prefix (e.g. `"model.layers.0.self_attn.q_proj"`);
  - parameters: `x`, `output_dir`, `bits=None`, `group_size=None`,
    `mode="affine"`, `x_dtype="float16"` or `"bfloat16"`, optional `scale_value_id=1`,
    `bias_value_id=2`, `name=None`, `force=False`;
  - computes reference `y` with the matching
    `mlx_affine_linear_w{2,3,4,5,6,8}a16{,_bf16}` helper (0.14.3 extends the
    0.14.0 4/8 helpers), writes a complete `v0.4` testcase directory through
    the existing `testcase` writer (`ExtractedTestcase` return; no new TestCase
    class), binds the matching `linear/mlx-affine-w{2,3,4,5,6,8}a16{,-bf16}/v1`
    contract, and records inputs `x`, `weight`, output `y`, plus
    `quantization_parameters` for scale/bias. Since 0.14.2 the saved `v0.4`
    quantization parameters preserve the `float16`/`bfloat16`/`float32` wire
    dtype of the imported scales/biases.
  - `origin.trace` must be deterministic and not contain a deleted temporary
    path (e.g. `mlx-affine-importer` or `mlx-affine-importer:<layer_prefix>`),
    via the approved additive `origin` keyword on `extract_operator`.
  - Note: real MLX shapes can be ambiguous without config hints (e.g. packed
    `[4096, 128]` + scales `[4096, 16]` matches both `(bits=4, group=64)` and
    `(bits=8, group=32)`; 0.14.3 adds non-power-of-two ambiguity pairs such as
    `(bits=3, group=64)` vs `(bits=6, group=32)` whenever `bits * group_size`
    matches); callers with `config.json` must pass explicit `bits` and
    `group_size`, and ambiguity fails closed.
- Lazy exports: add `unpack_mlx_uint32_weight`, `import_mlx_affine_weight`,
  `import_mlx_affine_linear_testcase` to `importers.__all__` / `_EXPORTS` and
  `inferref.quantization.__getattr__` / `__all__`; keep
  `import inferref.quantization` stdlib-only.

## 9. D8 — Optional `inferref[mlx]` frontend, doctor, packaging

Files: `pyproject.toml`, `inferref/frontend/mlx/*`, `inferref/doctor.py`,
`inferref/cli/main.py`, tests.

### 9.1 Packaging

```toml
mlx = [
    "mlx>=0.32; sys_platform == 'darwin'",
    "mlx[cpu]>=0.32; sys_platform == 'linux'",
    "mlx>=0.32; sys_platform == 'win32'",
    "mlx-cpu>=0.32; sys_platform == 'win32'",
]
mlx-lm = [
    "mlx-lm>=0.30; sys_platform == 'darwin'",
    "mlx-lm[cpu]>=0.30; sys_platform == 'linux'",
]
```

The `mlx-lm` extra intentionally omits Windows: upstream `mlx_lm` imports the
POSIX-only `resource` module and cannot load on native Windows (0.14.1).

Reason for the Windows deviation from the parent spec snippet: PyPI
`mlx==0.33.0` wheel metadata declares `mlx-cpu` only for
`platform_system == "Linux"` in its `[cpu]` extra; on Windows the `mlx`
wrapper imports only after `mlx-cpu` is installed explicitly (verified locally
with `mlx==0.33.0` + `mlx-cpu==0.33.0`). Document Python >= 3.11 for these
extras while core stays `>= 3.10`. Add pytest marker
`mlx: integration tests requiring the optional mlx package` (not excluded by
default; tests must skip cleanly when mlx is unavailable).

### 9.2 `inferref/frontend/mlx/convert.py`

- Always materialize with `mx.eval` before numpy conversion, including the
  lazy `view(uint16)` array created for `bfloat16` (0.14.1).
- `to_numpy` / `materialize_array` returns `(numpy_array, inferref_dtype)`:
  - float32/float16/uint8/uint32/int32/int64/bool -> matching numpy dtype and
    InferRef dtype name;
  - `mx.bfloat16` -> raw uint16 view (preserve bits), InferRef dtype
    `"bfloat16"`;
  - reject unsupported dtypes explicitly;
  - never silently upcast bfloat16 to float32;
  - ensure C-contiguous owned arrays.
- Accept optional injected `mx` adapter for fake-MLX unit tests (or duck-type
  arrays with `.dtype`/`.__array__`), so tests do not require real `mlx`.

### 9.3 `inferref/frontend/mlx/hierarchical.py`

- Public API:
  `compile_mlx_step_trace(model, inputs, *, output_dir, step_id="step", output_name="output", granularity="region", include_leaf_quantization=True, layer_pattern=DECODER_LAYER_PATTERN, model_name="unknown", seed=None, mx=None) -> TracePackage`.
  `granularity` accepts `"region"` or `"module"`. `"region"` (default)
  captures `WholeModel` plus nested `TransformerBlock`/`Attention`/`MLP`
  container spans and leaf modules. `"module"` captures `WholeModel` plus flat
  leaf modules only, skipping intermediate container spans (effective since
  0.14.1; previously an alias of `"region"`).
- Module/region capture only (no `mlx.core` op interception):
  - discover modules via `model.named_modules()` (raise
    `HierarchicalTraceError` if absent/empty or no layer path matches
    `layer_pattern` for a model with layers; allow flat models with at least
    one selected module).
  - select container modules: root `""` (`WholeModel@<step_id>`), paths
    matching `(?:^|\.)layers\.\d+$` (`TransformerBlock`), and children named
    `self_attn`/`linear_attn`/`attention` (`Attention`),
    `mlp` (`MLP`), `input_layernorm`/`post_attention_layernorm`/`*_norm`
    (leaf Norm).
  - select leaf modules: class names `QuantizedLinear`, `Linear`, `Embedding`,
    any name ending in `Norm`, module path leaf `lm_head` (`LMHead`), and
    projection leaf names `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,in_proj_qkv,in_proj_z,in_proj_a,in_proj_b,out_proj`.
  - intercept calls by temporarily replacing `__call__` on each distinct
    module class with a dispatcher keyed by module identity (instance
    `__call__` assignment does not intercept Python special-method lookup);
    the dispatcher only captures when `type(module) is cls`, so a subclass
    calling `super().__call__` is not double-captured when a base-class sibling
    is also selected (0.14.1); restore every patched class in `try/finally`.
    Re-entrant calls use a per-path stack.
  - call `mx.eval` at captured module boundaries (inputs on enter, outputs on
    exit) so lazy graphs do not accumulate; fake-MLX tests assert eval was
    called at region boundaries.
  - one synthetic operator per leaf module invocation:
    `namespace="mlx"`, `op=<leaf kind>`, `overload="module"`,
    `canonical_name="mlx.<kind>.module"`, execution indices `0..N-1`,
    positional args = materialized input arrays, result = output array,
    module_stack = path's module ids. Container modules create spans only,
    no synthetic operator. Skip spans with no leaf ops; fail closed if the step
    records zero leaf operators. `QuantizedEmbedding` maps to `Embedding` kind
    while still attaching its affine descriptor; duck-typed quantized detection
    requires all of `bits`, `group_size`, `mode` plus `weight`, `scales`,
    `biases`.
  - Since 0.14.2 tied embeddings are traced: for selected `Embedding`/
    `QuantizedEmbedding` modules whose class defines callable `as_linear`,
    `_ModuleDispatcher` also temporarily patches `as_linear` (restored in
    `finally`). Each `as_linear` invocation emits a leaf operator with
    `op=LMHead` (or `QuantizedLinear` when quantized) and region span path
    `<embed_path>.as_linear`, reusing the embedding module's interned weight/
    scale/bias values and `QuantizationSpec` descriptor.
  - Since 0.14.2 quantized leaves fail closed instead of dropping inputs:
    `_emit_leaf_op` rejects a quantized leaf whose invocation received more
    than one tensor input (e.g. MoE `QuantizedSwitchLinear(x, indices)` /
    `QuantizedGatherMM`), and `_prepare_quantized_leaf` rejects non-2D logical
    weight shapes (e.g. 3D `[num_experts, out, in_packed]` stacks) when
    `leaf_kind == QUANTIZED_LINEAR`. Dedicated MoE quantized ops are deferred
    to 0.15.
  - values: full capture payloads written with `inferref.tensor.codec.write`
    under `tensors/v<8-digit>.irtensor`; canonical contiguous strides;
    external inputs marked `role="input"` with `graph.inputs`; final output
    `role="output"` with `graph.outputs`; intermediate activations
    `role="activation"`; weights/parameters `role="parameter"` with
    `qualified_name="<path>.weight"` etc. `graph.recompute_links()` after
    building.
  - regions: derive boundary with `inferref.region.boundary.derive_boundary`
    for each span's node ids, deterministic ordering (parents before children
    at same first index, then path), semantic `Annotation(type="semantic",
    name=<kind>, confidence=1.0)`, `creation_method="module"`,
    `source_ids=()`.
  - manifest: `frontend=NamedVersion("mlx", "0.1")`,
    `reference_framework=NamedVersion("mlx", <mx version or "unknown">)`,
    `execution.device` normalized `cpu`/`metal`/`cuda` (with index when
    present), `capture.tensor_policy="full"`, `source_mapping=False`,
    `module_mapping=True`, `model.name=model_name`, `environment.packages`
    includes `mlx` and `mlx-lm` when known. If any value has quantization,
    set `manifest.format_version = QUANTIZED_FORMAT_VERSION` (`"1.0"`),
    otherwise `"0.1"`.
  - `validate_package(package, check_payloads=True)` must report zero errors;
    raise `HierarchicalTraceError` on validation errors.
- Automatic leaf quantization (`include_leaf_quantization=True`):
  - detect QuantizedLinear by class name `QuantizedLinear` (or attributes
    `bits`, `group_size`, `mode` + `weight`/`scales`/`biases`):
    require `bits in _MLX_BITS = (2, 3, 4, 5, 6, 8)` (0.14.3 extends the 0.14.0
    `(4, 8)` pair), `group_size in (32, 64, 128)`, `mode == "affine"`, and
    presence of `weight`, `scales`, `biases`; otherwise raise
    `HierarchicalTraceError` (fail closed, never silently drop).
  - unpack weight with M2 `unpack_mlx_uint32_weight`; weight trace value uses
    `dtype=spec.storage_dtype` (`uint2` packed for 2-bit, `uint4` packed for
    4-bit, `uint8` for 3/5/6/8-bit), `shape=logical_shape`, data = logical
    uint8 codes. Attach `QuantizationSpec(scheme=mlx-affine-uint{2,3,4,5,6,8}/v1,
    storage_dtype=..., logical_shape=..., scale_value_id=..., bias_value_id=...,
    granularity="per_group", axis=rank-1, group_size=group_size)`; codes are
    validated against the scheme-aware code range (0.14.3).
  - scales/biases trace values preserve source dtype: float32 -> `float32`,
    float16 -> `float16`, mx.bfloat16 -> `bfloat16` (uint16 carrier), shape
    `spec.parameter_shape`. Both referenced by descriptor.
  - QuantizedLinear op positional args = `[x, weight_codes]`; optional
    unquantized `bias` attribute becomes keyword arg `"bias"` (converted with
    `convert.to_numpy`); result = y.
- `inferref/frontend/mlx/__init__.py` lazily exports
  `compile_mlx_step_trace`, `trace_mlx_lm_step`, `HierarchicalTraceError`,
  `LeafQuantization`? (not required; at minimum the two trace functions and
  error) and raises a clear `ImportError` with `pip install "inferref[mlx]"`
  guidance when real `mlx` is missing.

### 9.4 `inferref/frontend/mlx/mlx_lm.py`

- `trace_mlx_lm_step(model, prompt_tokens, *, cache=None, output_dir, step_id="step", output_name="output", model_name="unknown", **kwargs) -> TracePackage`.
- Since 0.14.2 the helper does not import `mlx_lm`; it wraps the caller-supplied
  compatible model and works on Windows `mlx-cpu` and anywhere a model with
  `named_modules()` is available. (The optional `mlx-lm` extra remains
  macOS/Linux only because upstream `mlx_lm` imports POSIX-only `resource`.)
- `prompt_tokens` must be a 2D `[batch, seq_len]` array or nested integer
  sequence; 1D Python lists/tuples, empty sequences and non-2D arrays fail
  closed with `HierarchicalTraceError` explaining the 2D requirement.
- Support prefill (multi-token `prompt_tokens` array) and single-token decode
  (`cache` passed through where the model accepts it); no `mx.metal.*` or
  macOS wired-memory calls; device-agnostic.
- Wrap the model call in a single-array-returning adapter if the mlx-lm model
  returns a tuple/container, passing through the same `compile_mlx_step_trace`.

### 9.5 `doctor.py` and CLI

- Extend device regex to `(?:cpu|cuda|xpu|metal)(?::[0-9]+)?`.
- Add optional `--frontend {auto,pytorch,mlx,all}` (default `auto`) to
  `inferref doctor`, threaded into `run_doctor(..., frontend=...)`.
- Keep `DOCTOR_FORMAT` / `DOCTOR_FORMAT_VERSION` and all existing `torch`
  check IDs/messages/JSON keys. Additive `frontends` top-level section:
  `{"pytorch": {"installed": bool, "version": str|None}, "mlx": {"installed": bool, "version": str|None, "backend": "cpu"|"metal"|"cuda"|None, "backend_ok": bool, "mlx_lm_version": str|None}}`.
- Checks:
  - `frontend.torch` existing semantics (warn when auto and missing, fail when
    explicitly requested).
  - `frontend.mlx` pass with `MLX <version> (<backend>)` when importable and
    backend works; fail when mlx explicitly requested and missing or wrapper
    installed without working backend (`ImportError`/`DLL load failed` etc.,
    e.g. `mlx` without `mlx-cpu`); warn when auto and missing; include
    remediation (`pip install "inferref[mlx]"`).
  - `frontend.mlx_lm` optional: pass with version when importable, else
    warn/skip without failing core doctor unless mlx-lm explicitly requested
    (no `--frontend mlx-lm` value; just report in `frontends`).
  - `device.metal.availability` / smoke when mlx backend metal; for mlx cpu
    backend add `device.cpu.mlx.smoke` or `device.mlx.cpu.smoke` check that
    runs a tiny `mx.eval` arithmetic/copy (do not conflict with torch
    `device.cpu.*` IDs).
  - requested `cpu`/`cuda`/`xpu`/`metal` with `--frontend pytorch`: preserve
    existing torch semantics; `metal` is unsupported for pytorch -> fail with
    structured `device.request`/`device.metal.availability`.
  - requested device with `--frontend auto`: pass if at least one installed
    frontend supports/smokes it; fail if none (keeps existing
    `run_doctor("cpu")` failing when torch is blocked and mlx absent).
  - requested device with `--frontend all`: both installed frontends must
    support/smoke it (missing one fails).
- `render_doctor` remains readable; additive lines for new checks.

## 10. D9 — `evaluation_mcp.py` tool parity

Files: `inferref/agent/evaluation.py`, `inferref/agent/evaluation_mcp.py`
(plus `inferref/agent/evaluation_host.py` only if workspace/protected-path
support needs a directory copy).

### 10.1 Tool set and benchmark manifest compatibility

- Keep `REQUIRED_TOOLS = ("inferref_capabilities", "inferref_context",
  "inferref_run_engine")` for existing manifests.
- Add `EVALUATION_TOOLS` = the 3 core tools + 9 alignment/verification tools:
  `inferref_alignment_init`, `inferref_alignment_plan`,
  `inferref_alignment_run`, `inferref_alignment_status`,
  `inferref_alignment_summary`, `inferref_alignment_narrow`,
  `inferref_alignment_note`, `inferref_alignment_report`,
  `inferref_verify_patch`.
- `EvaluationBenchmark.load`: `candidate.required_tools` must be a subset of
  `EVALUATION_TOOLS` and must contain all `REQUIRED_TOOLS` (core three are
  always required; alignment/verify tools optional). Existing 3-tool manifests
  remain valid; update error text accordingly.
- `capabilities()`: `mcp_tools` advertises all `EVALUATION_TOOLS`; add
  `evaluation["alignment_available"]` bool and
  `evaluation["alignment_uris"]` (opaque URIs when available, else null).
- Optional manifest block (format_version stays `0.3`, additive):
  ```json
  "alignment": {
    "trace": "trace",
    "adapter": "adapter.json",
    "scenario": "scenario",
    "session_name": "alignment"
  }
  ```
  `trace` (directory) and `adapter` (file) must be entries of
  `workspace_template` (or under a directory entry); `scenario` optional.
  Extend `prepare_workspace` to copy directories (`shutil.copytree`) when a
  workspace template entry is a directory; `workspace_hashes` already walks
  directories. If the benchmark has no `alignment` block, alignment tools
  return clean structured errors.

### 10.2 Opaque URIs and session methods

- Fixed opaque URIs:
  - `ALIGNMENT_TRACE_URI = "eval://alignment/trace"`
  - `ALIGNMENT_ADAPTER_URI = "eval://alignment/adapter"`
  - `ALIGNMENT_SCENARIO_URI = "eval://alignment/scenario"`
  - `ALIGNMENT_SESSION_URI = "eval://alignment/session"`
- `EvaluationSession` adds:
  - `alignment_init(trace: str, adapter: str, session_dir: str | None = None, name: str | None = None, force: bool = False, scenario: str | None = None) -> AgentResponse`
  - `alignment_plan(session: str | None = None, trace: str | None = None, adapter: str | None = None) -> AgentResponse`
  - `alignment_run(session: str, adapter: str, limit: int = 1, boundaries: list[str] | None = None, continue_on_fail: bool = False, engine_revision: str | None = None, external_testcase: str | None = None, fixture_kind: str | None = None, fixture_tags: list[str] | None = None, comparator: str | None = None, atol: float | None = None, rtol: float | None = None, ignore_stride: bool = False, strict_layout: bool = False) -> AgentResponse`
  - `alignment_status(session: str) -> AgentResponse`
  - `alignment_summary(session: str) -> AgentResponse`
  - `alignment_narrow(session: str, boundary: str | None = None) -> AgentResponse`
  - `alignment_note(session: str, boundary: str, category: str, text: str, duration_minutes: float | None = None, milestone: str | None = None, target: str | None = None, author: str = "agent") -> AgentResponse`
  - `alignment_report(session: str, output: str | None = None, json_sidecar: str | None = None) -> AgentResponse`
  - `verify_patch(session: str, rebuild: bool = False, include_neighbors: bool = True) -> AgentResponse`
- URI policy:
  - `trace` must be `ALIGNMENT_TRACE_URI` when calling init; `adapter` must be
    `ALIGNMENT_ADAPTER_URI`; `session`/`session_dir` must be
    `ALIGNMENT_SESSION_URI` (or None where the signature allows defaulting to
    the session URI); `scenario` must be `ALIGNMENT_SCENARIO_URI`; any other
    value returns `status="error"`, code `"path_not_allowed"`.
  - `external_testcase` is not supported in blind evaluation (reject
    `"path_not_allowed"`); `alignment_report` outputs are restricted to the
    host session reports dir (opaque output/sidecar URIs not exposed; ignore
    caller-supplied paths or reject non-null with `path_not_allowed`).
  - host paths resolved internally: trace -> `workspace/<alignment.trace>`,
    adapter -> `workspace/<alignment.adapter>`, scenario ->
    `workspace/<alignment.scenario>`, session -> `root/alignment-session`
    (create/reuse by host). Never return host paths.
  - access_policy for service calls restricts reads to the benchmark workspace
    alignment trace/adapter/scenario and writes to the host alignment session
    dir; build_policy for `verify_patch` restricts writes to session dir and
    workspace adapter build outputs.
- `alignment_run` in evaluation proxy executes at most one boundary per call
  (`limit` forced/validated to 1; if caller passes `limit != 1`, return
  `AgentResponse.error(..., code="invalid_request")` without engine run).
  `verify_patch` is one verification action counted as one engine run.
- Single-testcase benchmarks (no `alignment` block): `alignment_init` returns
  `AgentResponse.error("alignment_init", "benchmark does not provide a visible hierarchical trace", code="alignment_unavailable")`; other alignment/verify
  tools without successful init return `required_tool_sequence`; no host path
  or reference payload leaks.
- Response scrubbing scope: the 9 alignment/verify tools
  (`inferref_alignment_*` and `inferref_verify_patch`) pass every response
  through `sanitize_alignment_response(response, session)` in both `full` and
  `status_only` modes, before `audit` and return. That helper recursively
  scrubs host paths: replace resolved workspace/root/session/trace/adapter/
  scenario paths with the opaque URI constants (longest prefix first), drop any
  `cwd`/`output_dir`/absolute path strings not covered, and ensure no raw
  reference tensor payloads (values arrays, flat or nested numeric payload
  lists, `inputs` data, etc.) appear while preserving metadata such as
  `shape`/`stride`/ids/counts (metadata integer lists are ids/shape only,
  never tensor data). Redacted numeric payloads use
  `{"redacted": "numeric_payload", "length": <count>}`. The 3 core tools (`inferref_capabilities`,
  `inferref_context`, `inferref_run_engine`) do not pass through
  `sanitize_alignment_response`; they retain their existing opaque-URI paths
  and `status_only` reduction. `sanitize_evaluation_response` remains the
  `status_only` reducer for all 12 tools.
- `status_only` mode: `_status_only_data` adds allowlisted reductions for all 9
  new operations that contain only ids/status/counts/classification names
  (no paths, no payloads, no detailed diagnostics messages beyond the
  existing generic suppression). Full mode also must not leak host paths or
  oracle payloads.

### 10.3 Audit FSM

- `operation_by_tool` adds the 9 tool/operation pairs
  (`inferref_alignment_init` -> `alignment_init`, etc.).
- Track state in `load_audit` and `_validate_audit_record`:
  `capabilities_succeeded`, `context_succeeded`, `alignment_initialized`,
  `alignment_ran`.
- Per-tool rules (engine_runs delta 0 or 1 per record, never >1):
  - `inferref_alignment_init`: delta 0; requires capabilities succeeded; ok
    with no codes sets `alignment_initialized=True`; error allowed with
    exactly `["alignment_unavailable"]` or `["path_not_allowed"]` (or
    `["required_tool_sequence"]` before capabilities).
  - `inferref_alignment_plan/status/summary/narrow/note/report`: delta 0;
    ok requires capabilities + alignment_initialized; error codes allowed:
    `required_tool_sequence`, `path_not_allowed`, `alignment_unavailable`.
  - `inferref_alignment_run`: ok/pass/fail/error with delta 1 requires
    capabilities + alignment_initialized, no blocked codes (an executed
    response normalized to `invalid_request` error is allowed); delta 0
    rejected with exactly one of `required_tool_sequence`, `path_not_allowed`,
    `budget_exhausted`, or `invalid_request` (for `limit != 1`); execution
    sets `alignment_ran=True`.
  - `inferref_verify_patch`: delta 1 allowed with capabilities +
    alignment_initialized + alignment_ran and status in
    `{pass, fail, error}` and no blocked codes; delta 0 rejected with one of
    `required_tool_sequence`, `path_not_allowed`, `budget_exhausted`.
  - `inferref_run_engine` existing semantics unchanged; `context` unchanged.
- `budget_exhausted` applies when `self.engine_runs >= benchmark.max_engine_runs`
  for `alignment_run`/`verify_patch` too; rejected calls do not increment.

### 10.4 Server registration and tests

- `evaluation_mcp.py` registers all 12 tools with signatures aligned to
  `mcp_server.py` where meaningful (opaque URI parameters, no path arguments
  accepted), routes each through the session method, `session.audit(...)`,
  response scrubber for the 9 alignment/verify tools (the core 3 tools keep
  their existing opaque-URI paths and `status_only` reduction), and
  `sanitize_evaluation_response(...).to_dict()`.
- Server `instructions` mentions the alignment/verify loop for benchmarks that
  advertise alignment, and the capabilities response advertises all tools.
- `tests/agent/test_evaluation_mcp_parity.py` covers:
  - registered tool names include all `EVALUATION_TOOLS`; existing 3-tool
    manifests still load; `required_tools` validation rejects unknown tools
    and missing core tools;
  - single-testcase benchmark alignment calls return clean structured errors
    and audit remains valid;
  - a hierarchical evaluation benchmark (temp fixture with `trace/`,
    `adapter.json`, `engine.py`, optional `scenario/`) completes
    `capabilities -> context -> alignment_init -> alignment_plan ->
    alignment_run -> alignment_narrow -> verify_patch` (and status/summary/
    report/note) within budget; audit validates; budget exhaustion rejects
    further alignment/verify runs;
  - full and status_only responses contain no host paths (`workspace`, `root`,
    benchmark directory, trace/adapter/session paths) and no reference array
    payloads;
  - existing `tests/agent/test_repair_evaluation.py` and
    `tests/agent/test_mcp_verify_patch.py` stay green.

## 11. Release gate & verification matrix

- `0.14.0` gate: W1 (M1) + W2 (M2) + W3 (M3) + W4 (M4) + docs/skill/version
  alignment, all reviewed and merged, branch CI green, full pytest, Python
  3.10 core, C++ Release ctest 6/6, ruff, skill check, distribution check.
- `0.14.3` gate (added 0.14.3): full MLX affine `{2,3,4,5,6,8}` bit-width
  support reviewed and merged (core/contracts/helpers, C++ parity and goldens,
  importer bitstream/ambiguity, frontend all-widths), version/docs/skill
  alignment, ruff, focused core tests, full core/agent suites, C++ Release
  build/ctest/selftest, skill check, doc parity, and real `mlx==0.33.0`
  `@pytest.mark.mlx` parity on Windows `mlx-cpu`.
- Real MLX validation (local, not core CI dependency): `mlx==0.33.0` +
  `mlx-cpu==0.33.0` in Python 3.13 venv; `mlx-community/Qwen3.5-0.8B-4bit`
  downloaded to `.scratch/models/Qwen3.5-0.8B-4bit`; env-gated integration
  test `INFERREF_MLX_MODEL_DIR` verifies real checkpoint config
  (`group_size=64, bits=4, mode=affine`), real layer import/dequant parity
  with `mx.dequantize` (bit-exact float32), and `QuantizedLinear` trace
  region/quantization attachment.
- CI: add an `mlx-windows` job (Python 3.12/3.13, `pip install -e ".[dev,mlx]"`,
  `pytest -m mlx tests/mlx -q`) to branch and tag workflows
  if it is stable; branch/tag CI must be green before tagging. Do not let
  `mlx` become a core dependency or break the no-torch core jobs.

## 12. Reference-mode guidance (added 0.14.2)

InferRef provides two distinct reference modes for MLX affine layers. Pick the
mode that matches the question being answered; do not compare a kernel against
the wrong mode with bit-exact tolerances.

### 12.1 FP32 Mathematical Reference

- **Sources**: `inferref/quantization/importers/mlx.py` and
  `inferref/quantization/reference.py` (`dequantize_mlx_affine`,
  `mlx_affine_linear_w{2,3,4,5,6,8}a16{,_bf16}`, and the
  `linear_mlx_affine_*_reference` aliases), plus the C++ header
  `cpp/include/inferref/quantization.hpp`. The 0.14.3 bit-width extension does
  not change this guidance.
- **Semantics**: decode `scale`/`bias` (`float32`/`float16`/`bfloat16`) exactly
  to `float32`; compute `float32(q) * scale + bias` in `float32`; multiply in
  `float32`; add any unquantized bias in `float32`; round once to the declared
  output dtype (`float16` or `bfloat16`). No fused dequant+matmul and no
  BF16 intermediate rounding.
- **Use for**: offline importer correctness, standalone kernel math
  (dequantize and linear helpers), C++/Python bit-exact parity, and `v0.4`
  testcase references produced by `import_mlx_affine_linear_testcase`.
- **Comparison**: bit-exact against `dequantize_mlx_affine` and
  `mlx_affine_linear_*` (and the C++ golden outputs) when the engine implements
  the same float32 math.

### 12.2 MLX Native Execution Reference

- **Source**: live frontend trace from `compile_mlx_step_trace` /
  `trace_mlx_lm_step` (`inferref/frontend/mlx/hierarchical.py`) over
  `mlx.nn.QuantizedLinear`/`QuantizedEmbedding` (including tied
  `embed_tokens.as_linear`).
- **Semantics**: whatever the installed `mlx` backend actually executes, which
  may fuse dequantization and matmul, keep FP16/BF16 intermediates, and
  accumulate in FP32 DPAS/SIMD lanes in a different reduction order than
  numpy's float32 matmul.
- **Use for**: framework behavior parity, real `mlx-community/*` checkpoint
  validation, and checking that an engine reproduces what MLX itself computes.

### 12.3 Tolerance calibration for fused kernels

- Never require bit-exact equality across different reference modes or
  arithmetic orders (for example, comparing a fused FP16/BF16-dequant +
  FP32-DPAS kernel bit-exactly to the FP32 Mathematical Reference, or an
  offline importer reference bit-exactly to a live MLX trace when MLX fuses
  the op).
- Start ULP-aware for reduced-precision outputs. For `float16` outputs allow a
  small number of ULPs (for example `rtol` around `1e-2` and `atol` around
  `2e-3` for hidden sizes of a few thousand); for `bfloat16` outputs allow
  wider tolerances because the mantissa is 7 bits (for example `rtol` around
  `2e-2`, with `atol` scaled to output magnitude). Decoding FP16/BF16
  parameters to `float32` is exact; the divergence comes from fused
  accumulation and rounding order, not parameter decoding.
- Tighten intermediate checks first. When debugging, compare the dequantized
  weight (`dequantize_mlx_affine` vs `mx.dequantize`) before comparing linear
  outputs; when FP32 intermediates (for example DPAS accumulation in float32)
  are expected, tighten `atol`/`rtol` after empirically measuring the maximum
  observed error across representative shapes and values on the target device.
- Calibrate empirically on the target hardware and checkpoint, and record the
  chosen `atol`/`rtol` together with the contract ID, output dtype and
  reference mode in the alignment session or engine adapter instead of
  hard-coding one tolerance for every mode.
