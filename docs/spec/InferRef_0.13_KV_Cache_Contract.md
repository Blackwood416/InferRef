# InferRef 0.13 KV-cache contract freeze

- Status: approved for Wave 1 (2026-12-17)
- Applies to: M1 quantized KV contracts, scenario drift tracking, and the
  minimal `scaled-fp8-e4m3fn/v1` descriptor pulled into Wave 1.
- Source: [InferRef_0.13_Quantization_and_Agent_Loop.md](InferRef_0.13_Quantization_and_Agent_Loop.md)
  §5 and §7.1; execution plan D2/D3.

## 1. Canonical tensor shapes

| Tensor | Shape | Notes |
| --- | --- | --- |
| `cache_k_in`, `cache_v_in` | `[batch, kv_heads, capacity, head_dim]` | rank 4; sequence axis is 2; head axis is 1; head_dim is 3 |
| `new_k`, `new_v` | `[batch, kv_heads, new_tokens, head_dim]` | rank 4; same batch/kv_heads/head_dim as cache |
| `position` | single-element `int32` or `int64` tensor (shape `[]` or `[1]`) | `0 <= position <= capacity - new_tokens` |
| `cache_k_out`, `cache_v_out` | same shape as input cache | new tokens written at `position:position+new_tokens`; other positions unchanged |
| `query` | `[batch, query_heads, query_seq, head_dim]` | rank 4; `query_heads % kv_heads == 0` |
| `cache_k`, `cache_v` | `[batch, kv_heads, capacity, head_dim]` | quantized KV cache; same capacity for K and V |
| `attn_output` | `[batch, query_heads, query_seq, head_dim]` | same dtype as `query` |

`new_tokens` must be positive. Empty caches, zero head_dim, zero kv_heads and
mismatched K/V shapes are rejected. `position` is a single-element tensor (shape
`[]` or `[1]`), not a Python int; multi-element or non-integer tensors are
rejected.

## 2. Granularity mapping

Contract prose uses four names. On the wire they map to the existing
`QuantizationSpec` vocabulary; no new granularity strings are added.

| Contract name | `QuantizationSpec.granularity` | `axis` | `group_size` | Parameter shape for cache `[B,H,C,D]` |
| --- | --- | --- | --- | --- |
| `per_tensor` | `per_tensor` | `null` | `null` | `()` |
| `per_head` | `per_axis` | `1` | `null` | `(H,)` |
| `per_token` | `per_axis` | `2` | `null` | `(C,)` |
| `per_group` | `per_group` | `3` | `g >= 1` | `(B, H, C, ceil(D / g))` |

The scale parameter is always `float32` with finite strictly positive values.
For `affine-int8/v1`, the optional zero point is `int8` with the same shape and
values in `[-128, 127]`; `zero_point_value_id=null` means symmetric zero point
0. For `scaled-fp8-e4m3fn/v1`, `zero_point_value_id` and `codebook*` fields must
be null; only symmetric scale multiplication is supported.

`kv-cache/quantized-append/v1` and `attention/sdpa-gqa-quant-kv/v1` require the
adapter feature token `quantization/kv-cache/v1` in addition to the derived
`quantization/<scheme>/<granularity>` tokens. Missing tokens fail preflight
before launching the engine.

## 3. Minimal `scaled-fp8-e4m3fn/v1` (Wave 1)

Wave 1 owns only the descriptor needed by M1:

- `scheme = "scaled-fp8-e4m3fn/v1"`, `storage_dtype = "float8_e4m3fn"`,
  `compute_dtype = "float32"`, `rounding = "nearest_even"`,
  `saturation = "clamp"`.
- `granularity` is `per_tensor`, `per_axis` (`axis` 1 or 2), or `per_group`
  (`axis = 3`, `group_size >= 1`); `per_block`/`block_shape` are deferred to
  M3/Wave 4.
- Dequantization: `decode_e4m3fn(code) * scale` in float32, with the scale
  broadcast according to the table in §2. Non-finite codes or non-positive
  scales fail closed.
- Quantization used by the reference: `q = encode_e4m3fn(clamp(value / scale,
  -448.0, 448.0))` with round-to-nearest-even and saturation to the finite
  E4M3FN range; NaN/Inf source values are rejected. The encoded code is the raw
  uint8 FP8 bit pattern.
- `scaled-fp8-e5m2/v1`, 2D `per_block`/`block_shape`, the
  `linear/scaled-fp8/v1` contract and `quantization/scaled-fp8/v1` belong to
  M3/Wave 4 and must not be required by Wave 1 tests.

## 4. `kv-cache/quantized-append/v1`

### 4.1 Inputs and outputs

Contract inputs, in order: `cache_k_in`, `cache_v_in`, `new_k`, `new_v`,
`position`. Contract outputs: `cache_k_out`, `cache_v_out`.

Contract Schema v0.1 has fixed output roles. Updated dynamic scale/zero-point
tensors are therefore carried as immutable `quantization_parameters` referenced
by the output quantization descriptors, not as extra observable output roles.
The Python reference returns them explicitly as `scale_k_out`, `scale_v_out`,
and (for asymmetric INT8) `zero_point_k_out`, `zero_point_v_out` fields.

### 4.2 Reference semantics

1. Validate cache/new/position shapes and dtypes, and validate the input
   quantization descriptors and parameter shapes/dtypes.
2. Dequantize the input K/V cache to float32 views (using the input descriptors).
3. Quantize `new_k`/`new_v` into the cache storage dtype at the declared
   granularity:
   - `affine-int8/v1`: `code = clamp(round_to_nearest_even(x / scale) +
     zero_point, -128, 127)`; zero point is 0 when absent.
   - `scaled-fp8-e4m3fn/v1`: the quantization rule in §3.
4. Write the quantized new tokens into `position:position+new_tokens`; copy
   untouched cache slots unchanged. Output descriptors are identical to the
   input descriptors except for updated parameter value IDs when dynamic
   per-token/per-group parameters are used.
5. For static `per_tensor`/`per_head` parameters, the input parameters are
   reused unchanged. For `per_token`/`per_group`, the input parameter tensors
   cover the full capacity; if the reference is asked to compute dynamic
   parameters, it recomputes only the new-token slices and preserves all other
   slices:
   - FP8 per token/group: `scale = max(abs(values)) / 448.0`, or `1.0` when the
     maximum is zero.
   - INT8 symmetric (`zero_point_value_id=null`): `scale = max(abs(values)) /
     127.0`, or `1.0` when the maximum is zero.
   - INT8 asymmetric: `scale = (max - min) / 255.0`, or `1.0` when
     `max == min`; `zero_point = clamp(round_to_nearest_even(-128 - min / scale),
     -128, 127)`. All computations use float32 inputs and round-to-nearest-even.
6. Return the quantized output cache tensors and float32 dequantized views for
   comparison/drift tracking.

## 5. `attention/sdpa-gqa-quant-kv/v1`

### 5.1 Inputs and outputs

Required contract inputs: `query`, `cache_k`, `cache_v`. Contract outputs:
`attn_output`. Optional testcase inputs `attention_mask` and `scale` are allowed
as extra inputs (Contract Schema v0.1 does not have optional role slots); they
are validated by the reference and by the contract's input validator when
present.

### 5.2 Reference semantics

1. Dequantize `cache_k` and `cache_v` to float32 using their descriptors.
2. Expand KV heads by `query_heads // kv_heads` (GQA/MQA; `1:1`, `4:1`, `8:1`
   are required test cases).
3. `scale` defaults to `1 / sqrt(head_dim)`; a provided scalar must be finite.
4. If `attention_mask` is present, it is a bool tensor broadcastable to
   `[batch, query_heads, query_seq, capacity]` where `True` means attend; masked
   logits are set to `-inf` before softmax. If all positions in a row are masked,
   the output row is zero. If absent, all cache positions attend.
5. Compute `scores = (query @ expanded_k^T) * scale` in float32, apply stable
   softmax (subtract row max), multiply by expanded V in float32, and cast the
   final result once to the declared output dtype (query dtype: float16,
   bfloat16, or float32). No intermediate dtype rounding.

## 6. Scenario drift tracking

`Scenario` v0.1 remains unchanged by default. An optional top-level `drift`
object enables reference-vs-quantized trajectory tracking:

```json
"drift": {
  "reference": "drift_reference",
  "states": ["kv"]
}
```

`drift.reference` is a contained directory under the scenario root. For each
step id and each listed state slot, the reference tensor is read from
`<reference>/steps/<step_id>/<state_name>.irtensor` as an unquantized
float32/float16/bfloat16 tensor. `drift.states` defaults to all declared state
slots when omitted. Missing reference files fail closed with a structured
`scenario_drift_reference_missing` error. The engine state slot may be
quantized; when it is, it is dequantized using the step testcase's bound output
quantization descriptor and `quantization_parameters` before metrics are
computed.

Per step, the run record includes a `drift` object mapping state name to:

- `cosine_similarity`: flattened float64 dot product divided by the product of
  float64 L2 norms; `1.0` when both vectors are zero, `0.0` when exactly one
  norm is zero;
- `max_abs_error`: `max(abs(engine_float32 - reference_float32))` computed in
  float64;
- `l2_drift`: `sqrt(sum((engine_float32 - reference_float32)^2))` in float64.

Non-finite values produce `null` metrics and a structured diagnostic rather than
silently comparing NaN. Drift metrics are additive fields; existing Scenario
v0.1 reports without `drift` are unchanged.

## 7. Acceptance tests (Wave 1)

- INT8 symmetric and asymmetric caches, `per_tensor`, `per_head`, `per_token`,
  `per_group` with odd head_dim tails.
- `scaled-fp8-e4m3fn/v1` caches with per-tensor/per-head/per-token/per-group
  scales and exact encoded/decode round trips.
- SDPA GQA ratios `1:1`, `4:1`, `8:1`, optional bool mask, optional scale, and
  float16/bfloat16/float32 output casting.
- Contract validation rejects missing required roles, unexpected output roles,
  malformed position, shape/dtype mismatches and unsupported granularities.
- Adapter preflight returns `unsupported` when `quantization/kv-cache/v1` or a
  derived scheme/granularity token is missing.
- Scenario drift metrics match a committed float64 oracle and missing reference
  files fail closed.
- C++ `Testcase::Load` loads the committed KV testcases and matches
  `DequantizeInputToFloat32` bit-for-bit (W1c).
