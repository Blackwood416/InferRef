# InferRef 0.13 sub-byte and LUT quantization freeze

- Status: approved for Wave 1 (2026-12-17)
- Applies to: M2 2-bit packing, `lut-q2/v1`, optional `lut-q4/v1`, and the
  matching C++ reader/dequantizer.
- Source: [InferRef_0.13_Quantization_and_Agent_Loop.md](InferRef_0.13_Quantization_and_Agent_Loop.md)
  §6; execution plan D4/D5.

## 1. Wire codes and packed payload

Append to `inferref/ir/dtypes.py` and `cpp/include/inferref/irtensor.hpp`
without renumbering existing codes:

| Name | Wire code | Bits | Signed range |
| --- | ---: | ---: | --- |
| `int2` | 20 | 2 | `[-2, 1]` two's complement |
| `uint2` | 21 | 2 | `[0, 3]` |

`PACKED_DTYPES = frozenset({"int4", "uint4", "int2", "uint2"})`.
`PACKED_TENSOR_FORMAT_VERSION` remains `2`. `dtype_bits` returns `2` for
`int2`/`uint2` and `4` for `int4`/`uint4`. Payload size is
`(numel * bits + 7) // 8`; for 2-bit this is `(numel + 3) // 4` bytes.

### 1.1 Canonical 2-bit packing

Four logical elements per byte, **LSB-first**:

- element `4k + i` (`i in {0,1,2,3}`) occupies bits `[2i, 2i + 1]`;
- byte `k` is `sum(code(4k+i) << (2*i))` for the elements present;
- unused high bits in the final byte (when `numel % 4 != 0`) **must be zero**;
- signed `int2` values are two's complement: `0 -> 0`, `1 -> 1`, `2 -> -2`,
  `3 -> -1`; `uint2` values are `0..3`.

Both Python and C++ readers reject non-zero tail bits. Writers reject values
outside the logical range and reject implicit casts.

### 1.2 APIs

Python `inferref/tensor/packed.py`:

- `pack_subbyte(values, dtype) -> bytes` and
  `unpack_subbyte(payload, dtype, numel) -> np.ndarray`.
- Carrier dtype is `int8` for `int2`/`int4` and `uint8` for `uint2`/`uint4`;
  callers must pass an array with that exact dtype (no implicit cast).
- `pack_nibbles`/`unpack_nibbles` remain **restricted to `int4`/`uint4`** and
  keep their existing low-nibble-first behavior. They must reject `int2`/`uint2`
  even though those names are in `PACKED_DTYPES`.

`codec.py` uses the generalized functions for every packed dtype and validates
the appropriate tail mask (`0xf0` for odd 4-bit tails, `0xff << (2 * (numel %
4))` for 2-bit tails). `TensorView.payload_bytes` and `write_array` use the
same dispatch.

C++ `irtensor.hpp` mirrors the same rules in `IsPacked`, `DataTypeBits`,
`PayloadSize`, `AsFloat32`, `DecodeIRTensor` and `WriteIRTensor`. Existing
INT4/UINT4 payloads and tests must remain bit-identical.

## 2. Generalized LUT codebooks

`QuantizationSpec` (`inferref/quantization/spec.py` and
`cpp/include/inferref/quantization.hpp`) gains:

### 2.1 `lut-q2/v1`

- `storage_dtype = "uint2"`, `compute_dtype = "float32"`,
  `rounding = "none"`, `saturation = "none"`.
- `codebook_value_id` required; `codebook` is a non-empty identity string
  (for example `"custom-q2/v1"` or `"dflash2-q2/v1"`).
- `codebook` parameter is a 1D `float32` tensor of length `4`.
- `scale_value_id` required; `zero_point_value_id` must be `null`.
- `granularity in {"per_block", "per_group"}`; `group_size >= 1`; `axis` must be
  `null`.
- Both granularities use flattened row-major blocks: for flat index `i`,
  `block = i // group_size`, and the required scale shape is
  `(ceil(numel / group_size),)`. `per_block` and `per_group` are semantic labels
  for the same flattened block arithmetic in v1.
- Dequantization: `float32(codebook[code]) * float32(scale[block])`, with
  overflow rejection and code range validation.

### 2.2 `lut-q4/v1` (stretch)

Optional in W1b per D4. Same flattened block arithmetic as `lut-q2/v1`, but:

- `storage_dtype = "uint4"`, codebook length `16`, `codebook` non-empty;
- existing `nf4/v1` remains unchanged and still requires
  `codebook == "bitsandbytes-nf4/v1"` and `granularity == "per_block"`.

### 2.3 Descriptor and registry rules

- `to_dict`/`from_dict` include `codebook_value_id` and `codebook` for every
  codebook scheme (`nf4/v1`, `lut-q2/v1`, and `lut-q4/v1` when present).
- `parameter_shape` for LUT schemes is the flattened scale shape above.
- `validate_registry` validates codebook parameter dtype `float32` and length
  `4` (Q2) or `16` (Q4); NF4 remains length `16` with exact bitsandbytes values.
- `code_range` is `(0, 3)` for `uint2`, `(0, 15)` for `uint4`; zero point is not
  allowed for LUT schemes.
- Unknown schemes, wrong codebook lengths, empty identities, wrong storage
  dtypes and non-finite scales/codebooks fail closed.

## 3. Contracts and features

- `linear/lut-q2-w2a16/v1`: `x` float16, `weight` quantized `lut-q2/v1`,
  output `y` float16; float32 dequantize + matmul/accumulate; one nearest-even
  float16 output cast; no bias.
- `linear/lut-q2-w2a16-bf16/v1`: same with `x`/`y` bfloat16; float32
  dequantize + accumulate; one nearest-even bfloat16 output cast; no bias.
- Feature token `quantization/lut-q2/v1` is added to the contract feature
  vocabulary and both contracts. Derived scheme/granularity tokens
  (`quantization/lut-q2/v1/per_block`, `quantization/lut-q2/v1/per_group`) are
  also registered and must be declared by an adapter.
- `quantization/lut-q4/v1` is registered only if `lut-q4/v1` is implemented;
  it does not block the Q2 contracts.

## 4. Golden and acceptance requirements

- Python goldens cover `numel % 4 in {0, 1, 2, 3}` for `int2`/`uint2`, all
  logical code values, and non-zero tail rejection in both Python and C++.
- LUT-Q2 goldens cover cross-row `per_block` scales, odd `per_group` tails,
  arbitrary 4-entry codebooks and multiple codebook identities.
- `DequantizeInputToFloat32` matches Python float32 bit patterns exactly for
  all committed LUT-Q2 cases; optional LUT-Q4 cases use the same rule.
- No-Torch core tests import `int2`/`uint2` and `lut-q2/v1` without importing
  torch or adding a runtime dependency.
- Existing INT4/UINT4/NF4 tests, wire codes `1..19`, and tensor format version
  rules remain unchanged.
