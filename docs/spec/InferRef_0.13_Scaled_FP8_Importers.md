# InferRef 0.13 Scaled FP8, W8A8 Bias and Offline Importer Freeze

- Status: frozen 2026-12-17 for W4a/W4b/W4c
- Source scope: [InferRef_0.13_Quantization_and_Agent_Loop.md](InferRef_0.13_Quantization_and_Agent_Loop.md) §7
- Related: [InferRef_0.13_Execution_Plan.md](InferRef_0.13_Execution_Plan.md) W4a–W4c and
  [InferRef_0.12_W8A8_Contract.md](InferRef_0.12_W8A8_Contract.md)

This document freezes the M3 arithmetic, descriptors, contract roles and
importer projection rules. Code must not guess layouts not pinned here.

## 1. Scaled FP8 schemes

Add `scaled-fp8-e5m2/v1` with `storage_dtype="float8_e5m2"` next to the Wave 1
`scaled-fp8-e4m3fn/v1` (`storage_dtype="float8_e4m3fn"`).

Common descriptor rules for both schemes:

- `compute_dtype="float32"`. For backward compatibility with Wave 1 KV
  descriptors and C++ goldens, scaled FP8 accepts both
  `rounding="none"`/`saturation="none"` (new M3 descriptors) and the existing
  Wave 1 `rounding="nearest_even"`/`saturation="clamp"`; all other values
  fail closed. `zero_point_value_id=None`, `codebook_value_id=None`,
  `codebook=None`.
- `logical_shape` is a positive-dimension tuple equal to the tensor shape.
- `scale_value_id` is a required float32 parameter reference; scale values are
  finite and strictly positive.
- Decode each stored byte with the existing `float8_bytes_to_float32` rules
  (E4M3FN bias 7/mantissa 3, NaN only at `0x7f`; E5M2 bias 15/mantissa 2,
  IEEE-style Inf/NaN). Non-finite decoded codes fail closed; multiply decoded
  float32 by the broadcast scale in float32; overflow fails closed.

Granularities and scale shapes:

| Granularity | `axis` | `group_size` | `block_shape` | Scale shape |
| --- | --- | --- | --- | --- |
| `per_tensor` | `null` | `null` | `null` | `()` |
| `per_axis` | normalized axis in `[0, rank)` | `null` | `null` | `(logical_shape[axis],)` |
| `per_group` | normalized axis in `[0, rank)` | integer `>= 1` | `null` | `logical_shape` with `axis` replaced by `ceil(dim / group_size)` |
| `per_block` | `null` | `null` | optional `[bm, bn]` | rank 2 only: `(ceil(rows / bm), ceil(cols / bn))` |

Rules:

1. Wave 1 `per_tensor`, `per_axis` and `per_group` behavior is preserved for
   existing valid descriptors; W4a relaxes `per_axis`/`per_group` normalized
   axes to `[0, rank)` so linear tensors can use axis 0 or 1.
2. `per_block` is valid only for rank 2. If `block_shape` is omitted, the
   default is `[1, logical_shape[1]]` (one row-wise block per row). If present,
   it must be a JSON array of exactly two positive integers `[bm, bn]`.
3. `block_shape` is an optional descriptor field: it is serialized only when
   non-null, and `from_dict` accepts its absence or `null` for non-`per_block`
   granularities. Existing 1.0 descriptors without `block_shape` remain
   readable.
4. Quantized KV cache functions keep their existing restrictions: only
   `affine-int8/v1` and `scaled-fp8-e4m3fn/v1`, rank 4, `per_axis` axis 1/2,
   `per_group` axis 3; `e5m2` and `per_block` remain unsupported by KV cache.

## 2. `linear/scaled-fp8/v1`

- Inputs: `x` (`[M, K]`), `weight` (`[N, K]`); both carry an explicit
  `scaled-fp8-e4m3fn/v1` or `scaled-fp8-e5m2/v1` descriptor. The two operands
  may use different schemes and granularities.
- Outputs: `y` (`[M, N]`), ordinary tensor with dtype `float32`, `float16` or
  `bfloat16` (declared in the testcase manifest).
- No bias in v1; no integer accumulation.
- Reference arithmetic: decode `x` and `weight` to float32 with their scales,
  compute `inputs32 @ weights32.T` in float32, reject non-finite results, then
  cast once to the declared output dtype (nearest-even for float16/bfloat16).
- Reference API in `inferref/quantization/reference.py`:
  `linear_scaled_fp8_reference(inputs, input_spec, weights, weight_spec, *,
  values, output_dtype="float32") -> np.ndarray`.
- Feature tokens: contract feature `quantization/scaled-fp8/v1`, plus
  constituent tokens `quantization/scaled-fp8-e4m3fn/v1/<granularity>` and
  `quantization/scaled-fp8-e5m2/v1/<granularity>` for granularities
  `per_tensor`, `per_axis`, `per_group`, `per_block`. Adapter preflight requires
  the contract token and both operands' feature tokens.

## 3. `linear/w8a8-int32-accum-bias/v1`

- Inputs: `x` (`int8` codes with `affine-int8/v1` descriptor), `weight` (`int8`
  codes with `affine-int8/v1` descriptor), `bias` (ordinary float32 1-D tensor
  of shape `(N,)`).
- Outputs: `y` (`float32`, shape `(M, N)`), identical to
  `linear/w8a8-int32-accum/v1`.
- Accumulation and epilogue are exactly the frozen W8A8 v1 rules: per-group
  int64 sum with hard int32 range check, group order ascending, float32
  `sx * sw`, then `acc * scale`, then add to `y`; non-finite results fail
  closed. After all groups, add `float32(y[m,n] + bias[n])` in float32, then
  check finiteness. Bias is never added before scale/accumulation.
- `linear_w8a8_int32_reference` keeps its existing no-bias behavior and still
  rejects a non-`None` bias. Add
  `linear_w8a8_int32_bias_reference(inputs, input_spec, weights, weight_spec,
  bias, *, values)` for the bias contract.
- Feature tokens: `quantization/w8a8-int32-accum/v1` plus the existing
  constituent `quantization/affine-int8/v1/<granularity>` tokens.
- `linear/w8a8-int32-accum/v1` is unchanged.

## 4. Offline importers (`inferref/quantization/importers/`)

All importers are pure numpy, read-only, deterministic, and import no torch or
third-party library. Each returns a canonical `QuantizationSpec` plus float32 /
integer parameter arrays and a logical code array; unknown profiles, versions,
bit widths, `desc_act`, shapes, non-representable blocks or out-of-range values
fail closed with `QuantizationError`.

### 4.1 GGUF (`gguf.py`)

Parse little-endian GGUF v2/v3 headers, metadata KVs (types 0–12; unknown types
fail closed), tensor infos, alignment (`general.alignment`, default 32), and
raw tensor bytes. Reject duplicate names, unknown ggml types, out-of-bounds
offsets, and shape mismatches. Allowed ggml types:

- `Q8_0` (type 8, block 32): fp16 `d` + 32 int8 quants; dequant `d * q`.
  Project to `affine-int8/v1`, `per_group`, `group_size=32`, last-dim axis,
  symmetric (no zero point); `d` is widened to float32.
- `Q4_0` (type 2, block 32): fp16 `d` + 16 bytes; byte `j` packs element `j`
  in the low nibble and element `j + 16` in the high nibble (GGML layout);
  dequant `d * (q - 8)`. Project to `affine-uint4/v1`, `per_group`,
  `group_size=32`, last-dim axis, scale `d`, zero point parameter filled with
  `8`.
- `Q4_1` (type 3, block 32): fp16 `d` + fp16 `m` + 16 bytes packed with the
  same low-half/high-half nibble layout; dequant `d * q + m`. Representable as
  `affine-uint4/v1` only when `d > 0`, `z = -m / d` is an integer in `[0, 15]`,
  and `float32(-z * d) == m`; then scale `d`, zero point `z`; otherwise fail
  closed.
- `Q4_K` (type 12, super-block 256, 8 sub-blocks of 32): standard GGML
  `d`/`dmin`/6-bit scales/mins and 4-bit quants. Dequant
  `(d * sc) * q - dmin * min`. Project to `affine-uint4/v1`, `per_group`,
  `group_size=32`, last-dim axis, scale `float32(d * sc)`, zero point
  `z = (dmin * min) / (d * sc)`; require `z` finite integer in `[0, 15]` and
  `float32(z * scale) == float32(dmin * min)`, otherwise fail closed.
- `Q2_K` (type 10, super-block 256): standard GGML layout with 16 sub-blocks
  of 16 elements (16-byte scales, 64-byte 2-bit quants, fp16 `d`/`dmin`);
  dequant `(d * sc) * q - dmin * min`. Adjacent 16-element sub-blocks
  `2g`/`2g+1` are paired into one 32-element group and must share the same
  scale/min, otherwise fail closed. Project to `lut-q2/v1`, `per_group`,
  `group_size=32`, flattened row-major blocks, codebook
  `[0-z, 1-z, 2-z, 3-z]` (float32, identity `"gguf-q2k/v1"`), scale
  `float32(d * sc)`. Require one integer `z = (dmin * min) / (d * sc)` in
  `[0, 3]` shared by every group of the tensor with exact float32
  `float32(z * scale) == float32(dmin * min)`; otherwise fail closed.
- Every allowed tensor requires the last dimension divisible by 32 and
  row-major block alignment. Unsupported K-quant sub-variants fail closed.

### 4.2 AWQ and GPTQ (`awq.py`, `gptq.py`)

Common input mapping keys exactly `qweight`, `qzeros`, `scales`, `bits`,
`group_size`, `desc_act`; unknown keys fail closed. Require `bits == 4`,
`desc_act is False`, positive `group_size` dividing `in_features`, and exact
shapes/dtypes (`qweight`/`qzeros` int32, `scales` float16, float32, or uint16
carrying bfloat16 bit patterns).

- GPTQ: `import_gptq` requires an explicit `gptq_version` in `{1, 2}`.
  `qweight` shape `(in_features // 8, out_features)`; each int32 packs 8
  nibbles along input features in low-to-high order (nibble `i` is input
  `8*row + i`). `qzeros` shape `(num_groups, out_features // 8)`; each int32
  packs 8 zero points along output features. `scales` shape
  `(num_groups, out_features)`. Version 2 stores raw zero points; version 1
  stores `zero_point - 1` and adds one after unpacking, failing closed if the
  result exceeds 15.
- AWQ: `import_awq` requires an explicit `pack_order` in
  `{"awq_gemm", "linear"}`. `qweight` shape `(in_features, out_features // 8)`;
  `qzeros` shape `(num_groups, out_features // 8)`; `scales` shape
  `(num_groups, out_features)`. `pack_order="awq_gemm"` implements the
  AutoAWQ GEMM interleaved layout: unpacked nibble positions are mapped to
  logical output channels through the inverse order
  `[0, 4, 1, 5, 2, 6, 3, 7]` for both `qweight` and `qzeros` (equivalently,
  stored nibble positions contain logical channels `[0, 2, 4, 6, 1, 3, 5, 7]`).
  `pack_order="linear"` is the sequential low-to-high layout.

Both project to logical weight `[out_features, in_features]` with scheme
`affine-uint4/v1`, `per_group`, `axis=1`, `group_size`, scale parameter shape
`(out_features, num_groups)` (transpose of `scales`), and zero-point parameter
of the same shape unpacked to uint8. No AutoAWQ/AutoGPTQ import is used.

### 4.3 TorchAO (`torchao.py`)

Pure metadata projection helper accepting a mapping with keys exactly
`weight`, `scale`, optional `zero_point`, optional `code_dtype`, `bits`,
`group_size`, `granularity`, `axis`, `layout`. Require `layout == "affine"`,
`bits in {4, 8}`, no `desc_act`, and code dtype uint8 for `bits=4`
(`affine-uint4/v1`) or int8 for `bits=8` (`affine-int8/v1`); reject int8
`bits=4` unless explicitly declared as `affine-int4/v1` with
`code_dtype="int8"`. `weight` is the logical
`[rows, cols]` code array; `scale`/`zero_point` must be ordinary arrays whose
shapes equal the `QuantizationSpec.parameter_shape`. Unknown keys or
unsupported layouts fail closed. No torch import or tensor object is accepted.

## 5. W4a/W4b/W4c acceptance tests

- Scaled FP8 `(1, 128)` and `(128, 128)` blockwise references match an
  independent float32/float64 oracle; E4M3FN/E5M2 decode, scale broadcast,
  `block_shape` validation, malformed scale shapes, unknown schemes and
  non-finite decoded codes fail closed.
- `linear/scaled-fp8/v1` validation accepts both schemes and all four
  granularities and rejects wrong roles/shapes/dtypes/features; preflight
  requires `quantization/scaled-fp8/v1` plus operand tokens.
- W8A8 bias ordering test proves bias is added after the scale epilogue and
  before final output; existing `linear/w8a8-int32-accum/v1` and
  `linear_w8a8_int32_reference` behavior is unchanged; overflow rejection is
  preserved.
- Every importer profile has deterministic fixtures and fail-closed negatives
  (unknown version/type, bad shapes, non-representable Q4_1/Q4_K/Q2_K, wrong
  bits, `desc_act=True`, unknown keys); all importer tests run in a no-Torch
  subprocess with no model downloads.
- C++ W4b goldens cover per_tensor/per_axis/per_block `(1,128)` and
  `(128,128)` with bit-exact float32 parity; existing goldens stay unchanged.
