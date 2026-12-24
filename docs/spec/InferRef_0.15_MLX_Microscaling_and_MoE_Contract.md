# InferRef 0.15 MLX Microscaling & MoE `QuantizedSwitchLinear` Contract Freeze

- Status: frozen 2026-12-24 for the `0.15.0` implementation waves
- Parent scope: [InferRef_0.15_MLX_Microscaling_and_MoE.md](InferRef_0.15_MLX_Microscaling_and_MoE.md)
- Baseline: `0.14.3` (release commit `afa9c00`, tag `v0.14.3`)
- Rule: any change to a wire field, validation rule, helper name, contract ID
  or test expectation below requires updating this document before code lands.

## 1. Hard invariants

1. Core (`ir`, `tensor`, `quantization`, `contracts`, `testcase`, `alignment`,
   `cli`, `agent`) remains zero-torch and zero-mlx. Only `numpy>=1.24` is a
   runtime dependency. C++ stays header-only and dependency-free.
2. Do not bump `FORMAT_VERSION`, `QUANTIZED_FORMAT_VERSION`,
   `QUANTIZED_TESTCASE_VERSION`, `PACKED_TENSOR_FORMAT_VERSION`,
   `ENGINE_ADAPTER_VERSION`, `EVALUATION_VERSION` or `ATTESTATION_VERSION`.
3. Reuse frozen wire dtypes: `uint4` (19, packed), `float8_e4m3fn` (16), and
   `uint8` (**6**, not 10 — the parent spec's original `10` was a typo fixed in
   the tracked spec). No new `.irtensor` codes.
4. Existing non-microscaling `QuantizationSpec.to_dict()` output is
   byte-identical. `global_scale_value_id` is emitted only when set on
   `mlx-nvfp4/v1`.
5. Fail closed on E8M0 `0xFF`, FP8 E4M3 NaN (`0x7F`/`0xFF`), non-finite
   `global_scale`, `bias_value_id`/`zero_point_value_id` on microscaling
   schemes, invalid group size/shape/axis, and unrecognized multi-input
   quantized modules.

## 2. D1 — `QuantizationSpec` microscaling descriptor

File: `inferref/quantization/spec.py`

- Add:

  ```python
  MLX_MICROSCALING_SCHEMES = {
      "mlx-mxfp4/v1": "uint4",
      "mlx-mxfp8/v1": "float8_e4m3fn",
      "mlx-nvfp4/v1": "uint4",
  }
  MLX_MICROSCALING_GROUP_SIZE = {
      "mlx-mxfp4/v1": 32,
      "mlx-mxfp8/v1": 32,
      "mlx-nvfp4/v1": 16,
  }
  MLX_MICROSCALING_SCALE_DTYPES = {
      "mlx-mxfp4/v1": "uint8",
      "mlx-mxfp8/v1": "uint8",
      "mlx-nvfp4/v1": "float8_e4m3fn",
  }
  ```

- Add dataclass field `global_scale_value_id: int | None = None` (keyword-only
  dataclass already). Validation:
  - `scheme in MLX_MICROSCALING_SCHEMES`:
    - `storage_dtype == MLX_MICROSCALING_SCHEMES[scheme]`.
    - `compute_dtype == "float32"`, `rounding == "nearest_even"`,
      `saturation == "clamp"`.
    - `granularity == "per_group"`; `axis` is a non-negative int
      (`type(axis) is int`) less than rank; `group_size ==
      MLX_MICROSCALING_GROUP_SIZE[scheme]`.
    - `logical_shape` is a tuple of non-negative ints;
      `logical_shape[axis] >= 1` and divisible by `group_size`.
    - `scale_value_id` is a valid non-negative int; `zero_point_value_id is
      None`; `bias_value_id is None`; `codebook_value_id is None`;
      `codebook is None`; `block_shape is None`.
    - `global_scale_value_id` is allowed only for `mlx-nvfp4/v1`; when not
      None it must be a valid non-negative int distinct from
      `scale_value_id`. For `mlx-mxfp4/v1` and `mlx-mxfp8/v1` any non-None
      value raises `QuantizationError`.
  - For every other scheme (including MLX affine), `global_scale_value_id`
    must be `None`; any other value raises `QuantizationError`.
- `parameter_shape` for microscaling is the per-group shape: `logical_shape`
  with `axis` replaced by `logical_shape[axis] // group_size`.
- `dependencies`:
  - `mlx-mxfp4/v1`, `mlx-mxfp8/v1`: `(scale_value_id,)`.
  - `mlx-nvfp4/v1`: `(scale_value_id,)` when `global_scale_value_id is None`,
    else `(scale_value_id, global_scale_value_id)` (scale first, global_scale
    second).
- `code_range`: `uint4` -> `(0, 15)`; `float8_e4m3fn` -> `(0, 255)` (NaN byte
  rejection is numeric validation in `reference.py` / C++).
- `to_dict()`: existing fields unchanged; emit
  `"global_scale_value_id": self.global_scale_value_id` only when not None.
  No `bias_value_id` key is emitted for microscaling schemes.
- `from_dict()`:
  - For `mlx-nvfp4/v1`, `global_scale_value_id` is an optional expected field;
    if present it must be a non-negative integer (explicit null rejected);
    absent means `None`.
  - For all other schemes, `global_scale_value_id` is an unknown field and
    rejected; non-microscaling descriptors stay strict and byte-identical.
- `MLX_MICROSCALING_SCHEMES`/`GROUP_SIZE`/`SCALE_DTYPES` are the single source
  of truth used by `artifacts.py`, `reference.py`, importers and frontend.

## 3. D2 — Reference math and helpers

File: `inferref/quantization/reference.py` (plus lazy exports in
`inferref/quantization/__init__.py`)

- Public constants/helpers:
  - `FP4_E2M1_TABLE` exact tuple:
    `(0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)`.
  - `decode_e8m0_scale(raw)`: accepts uint8 numpy array (or equivalent);
    returns float32 array; `0xFF` raises `QuantizationError`; `e == 0`
    returns exact float32 `2**-127` (bits `0x00400000`, e.g.
    `np.ldexp(np.float32(1.0), -127)`); `1..254` returns exact
    `uint32(e) << 23` reinterpreted as float32.
- `dequantize_mlx_microscaling(codes, spec, *, values) -> np.ndarray`:
  - Validate `spec` is `QuantizationSpec` and in `MLX_MICROSCALING_SCHEMES`.
  - `codes` must be a `TensorView` with `dtype == spec.storage_dtype` and
    `shape == spec.logical_shape`.
  - Validate scale `TensorView`:
    - mxfp4/mxfp8: `dtype == "uint8"`, `shape == spec.parameter_shape`, reject
      any `0xFF` E8M0 byte before decoding; decode via `decode_e8m0_scale`.
    - nvfp4: `dtype == "float8_e4m3fn"`, `shape == spec.parameter_shape`;
      decode with existing `float8_bytes_to_float32(..., "float8_e4m3fn")`;
      reject `0x7F`/`0xFF` and any non-finite decoded value.
  - Expand scale along `spec.axis` per group (use `_expand`; exact
    divisibility already guaranteed by spec validation).
  - `global_scale`: only read when `spec.global_scale_value_id is not None`
    (only possible for nvfp4). Value must be a `TensorView` with
    `dtype == "float32"` and shape `()`; decode to scalar float32; require
    finite (any finite sign, including zero/negative, is accepted to match
    MLX's exact arithmetic; NaN/Inf fail closed).
  - Codes:
    - mxfp4/nvfp4: `raw` uint8 logical codes in `[0, 15]`; decode with
      `FP4_E2M1_TABLE[raw]` as float32.
    - mxfp8: `raw` uint8 bytes; decode with existing
      `float8_bytes_to_float32(raw, "float8_e4m3fn")`; reject any non-finite
      decoded value (NaN bytes).
  - Arithmetic, bit-exact with live `mlx==0.33.0` `mx.dequantize(...,
    dtype=mx.float32)`:
    - mxfp4/mxfp8: `result = decoded_weight * expanded_scale` in float32.
    - nvfp4 without `global_scale`: `result = fp4_values * expanded_scale` in
      float32.
    - nvfp4 with `global_scale`: compute `inv = float32(global_scale) /
      float32(448.0 * 6.0)` in float32 (one division, 2688 = 448*6), then
      `result = fp4_values * (expanded_scale * inv)` in float32 (inner
      `scale * inv` rounded before multiplying by fp4). This exact order was
      verified bit-for-bit against `mx.dequantize` over 100 random trials
      including negative/zero/subnormal `global_scale`.
  - Use `np.errstate(over="raise", invalid="raise", under="ignore")`; any
    non-finite result raises `QuantizationError`.
- Dispatch/validation:
  - `validate_parameters(spec, values)` dispatches microscaling to
    `_mlx_microscaling_parameters(spec, values)` which validates scale/global
    scale bytes and returns `(expanded_scale_float32, inv_float32_or_None)`.
  - `dequantize(...)` dispatches microscaling to
    `dequantize_mlx_microscaling`.
  - `_parameters(...)`, `quantize_affine(...)`, `linear_int4_reference`,
    `linear_int4_bf16_reference` reject microscaling schemes with
    `QuantizationError` (do not treat them as affine INT4/UINT4).
- Linear helpers (single nearest-even output cast, same pattern as MLX affine
  `_linear_reduced_precision`):
  - `mlx_mxfp4_linear_w4a16`, `mlx_mxfp4_linear_w4a16_bf16`
  - `mlx_mxfp8_linear_w8a16`, `mlx_mxfp8_linear_w8a16_bf16`
  - `mlx_nvfp4_linear_w4a16`, `mlx_nvfp4_linear_w4a16_bf16`
  - Aliases: `linear_mlx_mxfp4_w4a16_reference = mlx_mxfp4_linear_w4a16`,
    `linear_mlx_mxfp4_w4a16_bf16_reference = mlx_mxfp4_linear_w4a16_bf16`,
    `linear_mlx_mxfp8_w8a16_reference = mlx_mxfp8_linear_w8a16`,
    `linear_mlx_mxfp8_w8a16_bf16_reference = mlx_mxfp8_linear_w8a16_bf16`,
    `linear_mlx_nvfp4_w4a16_reference = mlx_nvfp4_linear_w4a16`,
    `linear_mlx_nvfp4_w4a16_bf16_reference = mlx_nvfp4_linear_w4a16_bf16`.
  - Lazy exports in `inferref/quantization/__init__.py` (`__all__` included).

## 4. D3 — Built-in contracts and capabilities

Files: `inferref/contracts/builtin.py`, `inferref/contracts/schema.py`,
`inferref/quantization/artifacts.py`

- Linear microscaling contracts (6), inputs `("x", "weight")`, outputs
  `("y",)`:
  - `linear/mlx-mxfp4-w4a16/v1`, `linear/mlx-mxfp4-w4a16-bf16/v1`
  - `linear/mlx-mxfp8-w8a16/v1`, `linear/mlx-mxfp8-w8a16-bf16/v1`
  - `linear/mlx-nvfp4-w4a16/v1`, `linear/mlx-nvfp4-w4a16-bf16/v1`
  - Validation: `x` ordinary float16 (or bfloat16) rank >= 1; `weight`
    quantized with exact scheme/storage, rank-2 `logical_shape`, `weight.dtype
    == storage_dtype`, `weight.shape == logical_shape`, `x.shape[-1] ==
    in_features`; `y` ordinary float16/bfloat16 with shape
    `x.shape[:-1] + [out_features]`.
  - `features=("quantization/mlx-microscaling/v1",)`.
- MoE `QuantizedSwitchLinear` contracts (18), inputs
  `("x", "indices", "weight")`, outputs `("y",)`, built by a parameterized
  helper:
  - Affine (12): `moe/mlx-switch-linear-affine-w{2,3,4,5,6,8}a16/v1` and
    `...-bf16/v1`.
  - Microscaling (6): `moe/mlx-switch-linear-mxfp4-w4a16/v1`,
    `moe/mlx-switch-linear-mxfp4-w4a16-bf16/v1`,
    `moe/mlx-switch-linear-mxfp8-w8a16/v1`,
    `moe/mlx-switch-linear-mxfp8-w8a16-bf16/v1`,
    `moe/mlx-switch-linear-nvfp4-w4a16/v1`,
    `moe/mlx-switch-linear-nvfp4-w4a16-bf16/v1`.
  - Validation: `x` ordinary float16/bfloat16 rank >= 2; `indices` ordinary
    integer dtype in `("int32", "uint32", "int64")`, shape broadcast-compatible
    with `x.shape[:-1]`; `weight` quantized 3D `logical_shape == [E, O, I]`,
    `spec.axis == 2`, `granularity == "per_group"`, exact scheme/storage and
    `weight.shape == logical_shape`; `x.shape[-1] == I`; `y` ordinary
    float16/bfloat16 with shape `broadcast(indices.shape, x.shape[:-1]) +
    [O]`.
  - `features=("moe/mlx-switch-linear/v1", "quantization/mlx-affine/v1")` for
    affine and `("moe/mlx-switch-linear/v1", "quantization/mlx-microscaling/v1")` for
    microscaling.
- `inferref/contracts/schema.py`: add `"moe/mlx-switch-linear/v1"` to the base
  `FEATURE_VOCABULARY` set (quantization tokens come from
  `QUANTIZATION_FEATURES`).
- `inferref/quantization/artifacts.py`:
  - `QUANTIZATION_FEATURES` adds `"quantization/mlx-microscaling/v1"` and
    `"quantization/mlx-mxfp4/v1/per_group"`,
    `"quantization/mlx-mxfp8/v1/per_group"`,
    `"quantization/mlx-nvfp4/v1/per_group"`.
  - `validate_registry` microscaling branch:
    - scale record dtype must equal `MLX_MICROSCALING_SCALE_DTYPES[scheme]`
      (`uint8` or `float8_e4m3fn`) and shape `spec.parameter_shape`;
    - optional `global_scale_value_id` record must be `float32` with shape `[]`;
    - no bias/zero-point/codebook dependency paths are taken.
- Built-in contract count becomes **57** (33 + 6 linear microscaling + 18 MoE).
  `tests/core/test_doc_entrypoint_parity.py` lower bound updates to `>= 57`;
  all 57 IDs must appear in `docs/AGENT_WORKFLOW.md` and `skills/**/*.md` for
  the parity gate.

## 5. D4 — C++ parity

File: `cpp/include/inferref/quantization.hpp` (plus selftest/goldens)

- Add `IsMlxMicroscalingScheme` / `IsMlxMicroscaling()` and fields
  `has_global_scale`, `global_scale_value_id`.
- `ParseQuantizationSpec`:
  - accept `mlx-mxfp4/v1` (`uint4`, group 32), `mlx-mxfp8/v1`
    (`float8_e4m3fn`, group 32), `mlx-nvfp4/v1` (`uint4`, group 16);
  - `compute_dtype=float32`, `rounding=nearest_even`, `saturation=clamp`,
    `granularity=per_group`, non-negative `axis` in range, `group_size` exact,
    `logical_shape[axis] >= 1` divisible by `group_size`;
  - `zero_point_value_id` must be null; `bias_value_id` is an unknown field
    (rejected); `codebook*`/`block_shape` rejected;
  - optional `global_scale_value_id` accepted only on `mlx-nvfp4/v1` (if
    present: non-negative integer distinct from `scale_value_id`); rejected on
    mxfp4/mxfp8; absent means none.
- `ParameterShape()` uses per-group shape for microscaling;
  `ParameterValueIds()`/dependencies return scale, plus global_scale for
  nvfp4 when present. `CodeRange()`: uint4 -> 0..15, float8_e4m3fn -> 0..255.
- `DequantizeQuantizationFloat32` microscaling branch (bit-exact with Python):
  - `DecodeE8M0(byte)` helper: `0xFF` throws `QuantizationError`; `0` returns
    exact float32 `2**-127` (bits `0x00400000` / `std::ldexp(1.0f, -127)`);
    `1..254` returns `std::ldexp(1.0f, e - 127)` or exact bit shift;
  - `FP4_E2M1_TABLE` exact 16-entry float32 table including `-0.0` at code 8;
  - codes: mxfp4/nvfp4 decode `uint4` codes 0..15 and map through table;
    mxfp8 raw bytes decode with existing `DecodeFloat8(bits, kFloat8E4M3FN)`
    and reject non-finite/NaN; scale: mxfp4/mxfp8 `uint8` E8M0 reject `0xFF`;
    nvfp4 `float8_e4m3fn` reject NaN/non-finite;
  - global_scale (nvfp4 only): parameter tensor `float32`, shape `{}` (empty
    shape vector, 1 element), finite; compute `inv = global_scale / (448.0f *
    6.0f)` in float32; per element:
    - no global_scale: `value = fp4 * scale` (or decoded fp8 * e8m0 for
      mxfp8);
    - with global_scale: `value = fp4 * (scale * inv)` in float32;
  - `RequireFiniteResult(value)` for every output.
- C++ selftest (`cpp/examples/quantization_selftest/main.cpp`) adds positives
  and negative descriptors/payloads covering all three schemes, E8M0 `0` exact
  `2**-127`, E8M0 `0xFF` reject, FP8 E4M3 NaN reject, nvfp4 with/without
  global_scale, non-finite global_scale reject, global_scale on mxfp4/mxfp8
  reject, id collision reject, wrong storage/group_size/rounding/axis/
  divisibility/bias reject.
- `scripts/generate_cpp_golden.py` adds microscaling cases (mxfp4, mxfp8,
  nvfp4 with and without global_scale; include E8M0 `e=0`/`254`, FP4 all 16
  codes including `-0.0`, FP8 E4M3 finite edge values, negative/zero
  global_scale in at least one case); regenerate
  `tests/fixtures/cpp_quantization_goldens/**` deterministically and update
  `tests/core/test_cpp_quantization_goldens.py` expectations.

## 6. D5 — Offline microscaling importer (W2)

Files: `inferref/quantization/importers/mlx.py`,
`inferref/quantization/importers/__init__.py`,
`inferref/quantization/__init__.py`, tests/builders

- Public functions (lazy-exported from `inferref.quantization` and
  `inferref.quantization.importers`):
  - `import_mlx_microscaling_weight(weight, scales, *, mode,
    scale_value_id, global_scale=None, global_scale_value_id=None,
    group_size=None) -> ImportedQuantization`
    - `mode` required keyword-only, exactly `"mxfp4"`, `"mxfp8"`, or
      `"nvfp4"`; bits fixed 4/8/4; group_size fixed 32/32/16 (if provided must
      equal fixed; otherwise `QuantizationError`).
    - `weight`: numpy `uint32`, rank >= 2, last dim words; `scales`: numpy
      `uint8`, shape `weight.shape[:-1] + (in_features // group_size,)`.
    - `global_scale`: forbidden (must be `None` and `global_scale_value_id`
      must be `None`) for mxfp4/mxfp8. For nvfp4, either both are None or
      both provided: `global_scale` numpy `float32` shape `()`, finite;
      `global_scale_value_id` non-negative int distinct from `scale_value_id`.
    - Validate scale bytes: mxfp4/mxfp8 reject `0xFF`; nvfp4 reject
      `0x7F`/`0xFF`.
    - Unpack codes via `unpack_mlx_uint32_weight(weight, bits=bits)` (bounded
      chunking); mxfp8 reject NaN code bytes `0x7F`/`0xFF`; mxfp4/nvfp4 codes
      are 0..15.
    - Build `QuantizationSpec(logical_shape=codes.shape, scale_value_id=...,
      global_scale_value_id=..., granularity="per_group",
      axis=len(codes.shape)-1, group_size=fixed, scheme=..., storage_dtype=...)`;
      return `_finalize(spec, codes, parameters)` with scale raw uint8 owned
      copy and global_scale float32 shape `()` owned copy when present.
  - `import_mlx_microscaling_linear_testcase(x, weight=None, scales=None, *,
    output_dir, layer_prefix=None, safetensors_path=None, mode,
    global_scale=None, global_scale_value_id=None, x_dtype="float16",
    scale_value_id=1, name=None, force=False) -> ExtractedTestcase`
    - `mode` required keyword-only.
    - Raw arrays path: requires `weight` and `scales` numpy arrays, no
      `layer_prefix`, no `safetensors_path`; `weight` may not be a path in this
      function unless `safetensors_path` is used (keep affine behavior where
      `weight` as path is accepted too if convenient; fail closed on mixed
      args).
    - Safetensors path: requires non-empty `layer_prefix`, reads exactly
      `<prefix>.weight` and `<prefix>.scales`; does not require
      `<prefix>.biases`; missing required keys fail closed; unselected
      tensors with unsupported dtypes still validated by `read_safetensors`;
      optional `global_scale` array may be passed as kwarg for nvfp4 (if
      safetensors also contains `<prefix>.global_scale`, it is not required and
      not automatically selected).
    - Rank-2 weight required `[out_features, in_features]`; `x` rank >= 1
      dtype float16 (numpy float16) or bfloat16 (uint16 carrier), last dim
      `in_features`.
    - Auto-allocate `global_scale_value_id` when `global_scale` is provided
      and `global_scale_value_id is None` (distinct from `scale_value_id`, x,
      weight, y ids); explicit id must be non-negative int distinct from all
      other ids; reject `global_scale_value_id` without `global_scale` or
      `global_scale` on mxfp4/mxfp8.
    - Write v0.4 testcase with:
      - weight codes storage dtype (`uint4` for mxfp4/nvfp4,
        `float8_e4m3fn` for mxfp8);
      - scale payload wire dtype `uint8` (mxfp4/mxfp8) or `float8_e4m3fn`
        (nvfp4); global_scale payload wire dtype `float32` shape `()`;
      - contract ID `linear/mlx-{mode}-w{bits}a16{,-bf16}/v1`; helper
        `mlx_{mode}_linear_w{bits}a16{,_bf16}`; operator name
        `linear_mlx_{mode}_w{bits}a16`; stable origin
        `mlx-microscaling-importer[:prefix]` (never temp path).
- `_finalize` in `importers/__init__.py` handles microscaling:
  - codes carrier uint8, shape logical_shape, code range 0..15 for
    mxfp4/nvfp4; mxfp8 reject NaN code bytes;
  - scale parameter numpy uint8 raw bytes shape parameter_shape; validate raw
    bytes (reject E8M0 `0xFF` / FP8 NaN);
  - global_scale parameter (when dependency) numpy float32 shape `()`,
    finite;
  - preserve existing affine/non-MLX behavior.
- `tests/core/test_importer_mlx.py` and
  `tests/fixtures/quantization_importers/builders.py` extended with
  microscaling fixtures/tests: 2-tuple import, safetensors import with
  unselected unsupported dtypes, fail-closed missing scales/biases/global_scale
  rules, native scale wire dtype in testcase, `validate_testcase` pass,
  testcase validation rejection for bad E8M0/FP8 NaN/non-finite global_scale,
  ambiguity/mode/group_size errors.

## 7. D6 — MoE `QuantizedSwitchLinear` (W3)

Files: `inferref/quantization/reference.py`,
`inferref/contracts/builtin.py`, `inferref/frontend/mlx/hierarchical.py`,
tests

- `switch_linear_mlx_reference(inputs, indices, weights, spec, *, values,
  bias=None, output_dtype="float16") -> np.ndarray`:
  - `inputs`: numpy array, dtype float16 for `output_dtype="float16"` or
    uint16 bfloat16 carrier for `"bfloat16"`; shape `(..., D_in)`, rank >= 2.
  - `indices`: numpy integer array dtype in `(int32, uint32, int64)`
    (reject bool/float/signed-negative/out-of-range); shape broadcastable
    with `inputs.shape[:-1]` (use `np.broadcast_shapes`); reject
    non-broadcastable; indices values must satisfy `0 <= idx < E` (fail
    closed).
  - `weights`: `TensorView` with 3D logical shape `(E, D_out, D_in)` matching
    `spec.logical_shape`; `spec` is validated `QuantizationSpec` for MLX
    affine or MLX microscaling, `granularity=="per_group"`, `axis==2`,
    `group_size` valid for scheme, `storage_dtype` matches.
  - `values`: mapping containing full 3D parameter TensorViews matching
    `spec.dependencies` and parameter_shape `(E, D_out, D_in // group_size)`
    (plus scalar `global_scale` shape `()` for nvfp4 when present).
  - `bias`: optional numpy float32 array shape `(E, D_out)`, finite; reject
    other dtype/shape.
  - Sparse active-expert behavior: broadcast indices to broadcast shape,
    flatten; find unique active expert IDs present; for each active expert
    only, slice `weights` and scale/bias/global_scale parameters to that
    expert (do not dequantize inactive experts; construct a slice spec with
    logical_shape `(D_out, D_in)`, axis 1, same scheme/group/value IDs) and
    call `dequantize`; compute `float32(x_e) @ float32(W_e).T` in float32
    (with errstate), add `float32(bias[e])` if present, round once to
    `output_dtype`, reject non-finite/overflow; assign to output positions.
    Output shape = broadcast leading shape + `(D_out,)`; bfloat16 output is
    uint16 carrier.
  - Empty broadcast shape / zero positions handled deterministically without
    dequantizing experts.
- `inferref/frontend/mlx/hierarchical.py`:
  - Add `QUANTIZED_SWITCH_LINEAR = "QuantizedSwitchLinear"` leaf kind.
  - `_looks_quantized`: class names `QuantizedLinear`, `QuantizedEmbedding`,
    `QuantizedSwitchLinear` return True; duck-typed modules require
    `bits`, `group_size`, `mode`, `weight`, `scales` (biases not required so
    affine missing biases still fails closed in `_prepare_quantized_leaf`;
    microscaling has no biases).
  - `_leaf_kind`: explicit class `QuantizedSwitchLinear` ->
    `QUANTIZED_SWITCH_LINEAR` (always recognized, like QuantizedLinear);
    unknown duck-typed quantized module remains `QUANTIZED_LINEAR` so
    unrecognized multi-input quantized modules still fail closed.
  - `_enter`: prepare quantized leaf for `QUANTIZED_SWITCH_LINEAR` as well as
    `QUANTIZED_LINEAR`/`EMBEDDING`.
  - `_emit_leaf_op`:
    - `QUANTIZED_LINEAR`/`EMBEDDING`: require exactly 1 tensor input (existing
      guard; update error message to say unrecognized multi-input quantized
      modules fail closed while `QuantizedSwitchLinear` is supported).
    - `QUANTIZED_SWITCH_LINEAR`: require `len(input_ids) >= 2` (x and
      indices, plus any optional dynamic inputs), never drop indices;
      with quantization attached, `positional = (TensorRef(input_ids[0]),
      TensorRef(input_ids[1]), ..., TensorRef(weight_id))` preserving every
      dynamic input in order, weight last; `keyword_args["bias"]` if
      unquantized bias present; op = "QuantizedSwitchLinear". If quantization
      disabled, positional = all input ids.
  - `_prepare_quantized_leaf` affine path: for `leaf_kind ==
    QUANTIZED_SWITCH_LINEAR` require weight logical shape rank 3 `(E,O,I)`
    and 3D `QuantizationSpec` (`axis=len-1=2`); for `QUANTIZED_LINEAR`
    require rank 2; reject other ranks fail-closed. Existing `as_linear`
    reuse keeps rank-2 behavior.
  - W3 implements only affine mode in `_prepare_quantized_leaf`; W4 extends
    modes mxfp4/mxfp8/nvfp4 and handles 3D QuantizedSwitchLinear microscaling.
- Built-in MoE contracts: 18 contracts as D3; validation helpers support
  broadcast shape check, integer indices dtype, rank-3 quantized weight
  (axis=2), and output shape/dtype; tests in `tests/core/test_mlx_moe.py`
  cover sparse active-expert dequantization (spy/patch dequantize or
  count), out-of-range/negative/non-integer indices fail-closed, broadcast
  shapes, bfloat16/float16 rounding, bias, affine all 6 widths + all 3
  microscaling schemes, contract acceptance/rejection, fake-MLX
  `QuantizedSwitchLinear` tracing preserving `(x, indices, weight)` with 3D
  spec axis=2, optional bias, and unknown multi-input quantized module still
  fail-closed. Do NOT edit `inferref/quantization/__init__.py` in W3 (W2 owns
  lazy importer exports there); import `switch_linear_mlx_reference` from
  `inferref.quantization.reference` in tests. W3 updates
  `tests/core/test_contract_registry.py`, `tests/core/test_contracts.py`,
  `tests/core/test_doc_entrypoint_parity.py` (bound >=57) and adds the 18 MoE
  contract IDs to `docs/AGENT_WORKFLOW.md` + `skills/inferref/SKILL.md` for
  parity (W1 already added the 6 linear microscaling IDs).

## 8. D7 — Frontend microscaling wiring, real MLX parity & release (W4)

Files: `inferref/frontend/mlx/hierarchical.py`,
`tests/core/test_frontend_mlx_unit.py`,
`tests/mlx/test_frontend_mlx_integration.py`, release docs/version

- `_prepare_quantized_leaf` supports `mode in ("affine", "mxfp4", "mxfp8",
  "nvfp4")`:
  - For microscaling modes require bits/group_size exact (mxfp4 4/32, mxfp8
    8/32, nvfp4 4/16); require `weight` uint32 rank 2 (QuantizedLinear) or
    rank 3 (QuantizedSwitchLinear) with logical shape computed from bits;
    `scales` required, dtype uint8 raw bytes, exact parameter shape; reject
    any `biases` attribute that is not None; validate raw bytes (E8M0 `0xFF`
    for mxfp4/mxfp8; FP8 E4M3 NaN `0x7F`/`0xFF` for nvfp4; mxfp8 codes also
    reject NaN bytes).
  - nvfp4 optional `global_scale` attribute: if present and not None, must
    convert to numpy float32 shape `()` (reject other dtype/shape), finite;
    intern as parameter with wire dtype `float32`, qualified name
    `<path>.global_scale`, cache key `(path, "global_scale")`; attach
    `global_scale_value_id` to spec. For mxfp4/mxfp8 any non-None
    `global_scale` attribute fails closed.
  - Intern scales with wire dtype: `uint8` for mxfp4/mxfp8; `float8_e4m3fn`
    for nvfp4 (carrier numpy uint8). Intern codes with storage dtype (`uint4`
    for mxfp4/nvfp4, `float8_e4m3fn` for mxfp8). Attach spec with scheme
    `mlx-{mode}/v1`, axis rank-1 (1 for 2D, 2 for 3D), fixed group_size.
  - Keep existing affine path behavior and MoE/multi-input fail-closed
    guards; `QuantizedSwitchLinear` supports both affine and microscaling in
    frontend.
- Real MLX integration tests (`@pytest.mark.mlx` in
  `tests/mlx/test_frontend_mlx_integration.py`, run with
  `E:/RiderProjects/InferRef/.scratch/mlx-venv/Scripts/python.exe`):
  - `mx.quantize(w, mode=m, ...)` → `import_mlx_microscaling_weight` →
    `dequantize_mlx_microscaling` bit-exact vs `mx.dequantize(...,
    dtype=mx.float32)` for mxfp4/mxfp8/nvfp4, nvfp4 both without and with
    `global_scale` (positive, negative, zero) across multiple shapes/values.
  - Live `mx.gather_qmm` parity for QuantizedSwitchLinear-style 3D weights:
    create a fake/frontend `QuantizedSwitchLinear` module (or use `mx.gather_qmm`
    directly) with affine and microscaling 3D weights and indices, compare
    reference `switch_linear_mlx_reference` with live MLX output (verify exact
    match where possible; document tolerance if MLX kernel accumulation order
    differs, and test bit-exact dequantized weights separately).
- Release alignment (`0.15.0`): bump version in `pyproject.toml` and
  `inferref/ir/version.py`; CHANGELOG, docs/releases/0.15.0.md, README,
  docs/index.md, docs/DISTRIBUTION.md, docs/AGENT_WORKFLOW.md, contract/spec
  docs, skills/inferref/**; ensure all 57 contract IDs and new commands/flags
  documented and doc parity/skill check pass; update lower bound >=57; add
  release notes with compatibility matrix and ambiguity/limitations. Follow
  the standing release procedure: CI green before tag, annotated tag,
  GitHub Release, PyPI upload of CI-built wheel/sdist, outside-repo fresh
  venv post-publish validation, status snapshot.

## 9. Test file location mapping

The parent spec's Section 4 uses shorthand paths; actual repository layout is:

- `tests/core/test_quantization_mlx_microscaling.py` (new; M1 Python ABI/math)
- `tests/core/test_importer_mlx.py` (extend; M2 importer)
- `tests/core/test_mlx_moe.py` (new; M3 MoE reference/contracts/frontend)
- `tests/core/test_frontend_mlx_unit.py` (extend; M4 fake-MLX microscaling)
- `tests/mlx/test_frontend_mlx_integration.py` (extend; M4 real-MLX)
- `tests/core/test_contract_registry.py`, `tests/core/test_contracts.py`,
  `tests/core/test_quantization_artifacts.py`,
  `tests/core/test_doc_entrypoint_parity.py`,
  `tests/core/test_cpp_quantization_goldens.py` (update expectations)
- `cpp/examples/quantization_selftest/main.cpp` + `scripts/generate_cpp_golden.py`
  + `tests/fixtures/cpp_quantization_goldens/**` (M1 C++ parity/goldens)
