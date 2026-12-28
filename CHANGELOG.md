# Changelog

User-facing changes belong here. Historical implementation evidence remains in
[development status](docs/dev/status/README.md).

## 0.15.1 — 2026-12-28

Hardening and release-consolidation patch implementing the 0.15.1
specification on top of the post-0.15.0 Stitch Loop wave (PRs #2–#55). Wire
formats, schema versions, existing contract versions and existing Python/C++
APIs are unchanged from 0.15.0.

### Added

- **C++ sparse MoE expert-slice dequantization**: header-only
  `DequantizeExpertSliceToFloat32` in `cpp/include/inferref/quantization.hpp`
  dequantizes a single expert from rank-3 `[E, O, I]` MLX affine
  (`uint2/3/4/5/6/8`) or MLX microscaling (`mxfp4`/`mxfp8`/`nvfp4`, with
  optional scalar `global_scale`) weights with `axis == 2` and `per_group`.
  It validates full descriptor/parameter shapes and payloads, computes exact
  packed byte offsets without materializing inactive experts, supports both
  `std::map` and `std::unordered_map` parameter maps, returns a canonical
  float32 `[O, I]` `IRTensor`, and matches `DequantizeQuantizationFloat32`
  bit-for-bit. Self-tests cover all nine schemes, positive/negative/zero
  `global_scale`, packed byte-boundary cases and fail-closed negatives.
- **MLX capability probing**: `inferref doctor` adds additive
  `frontends.mlx.capabilities` (`affine_bits`, `mxfp4`, `mxfp8`, `nvfp4`,
  `nvfp4_global_scale_matmul`) with exception-safe signature/docstring/tiny
  CPU probes; missing MLX or a missing backend still returns a complete,
  JSON-serializable schema without crashing.
- **Hierarchical nvfp4 `global_scale` fail-closed gate**:
  `compile_mlx_step_trace` raises a clear `HierarchicalTraceError` when a
  traced `nvfp4` module exposes `global_scale` on an MLX build that rejects
  `global_scale` on both `mx.quantized_matmul` and `mx.dequantize`. Builds
  that lack it only in `quantized_matmul` but support `mx.dequantize` remain
  capturable, and `mxfp4`/`mxfp8`/`affine` paths are unaffected.
- **Packaging and CI**: Python 3.11 classifier in `pyproject.toml`; Windows
  `cpp-windows` CircleCI install/`find_package(inferref_cpp CONFIG REQUIRED)`
  and `add_subdirectory(cpp)` consumer smoke tests; `.gitignore` covers
  `.scratch/` and all `cpp/build*` directories; shipped `0.14.3`/`0.15.0`
  specs marked `Implemented`.
- **Evaluation MCP follow-ups closed**: F4 redacts flat/nested numeric
  payload lists in alignment responses while preserving metadata lists
  (redacted payloads report `length`); F6 candidate prompts and Claude
  `--tools` expose every required tool and the alignment/verify loop, and
  manifests without an alignment block reject non-`init` alignment
  requirements; F7 attestation `visible.runs` counts all executed
  engine-consuming tools while `historical_passed` still reflects the visible
  engine run; F8 clarifies scrubber scope in the frozen contract.

### Changed

- Consolidated the post-0.15.0 Stitch Loop hardening wave (PRs #2–#55):
  pinned Ruff `E9/E722/F/EXE/B/UP`, mypy 2.4.1 with zero suppressions
  (including `scripts/.circleci` and `examples`), `RuntimeWarning` pytest
  filter, deterministic tests with a `benchmark` marker, per-leg JUnit skip
  budgets and expanded CI matrix (Windows agent, Linux MLX, Windows docs,
  FP8 zero-skip gates, nightly consolidation), C++ `-Werror`/`/WX`, CMake
  install/subproject guards, Debug ASan+UBSan self-tests, standalone
  C++17/C++20 header checks, release archive `--verify`, and hardened Agent
  workflow skill checks.
- Core/alignment/agent performance and reliability work from the same wave:
  lazy Graph/TracePackage indices and execution spans, SourceMapper frame
  walking/caches, alignment tail-read snapshot replay, prebuilt quantization
  registry and boundary evidence pre-indexing, cached trace/testcase
  validation and extraction indices, zero-copy/streaming tensor codec and
  C++ IRTensor/comparator/dequantizer paths, FP8 LUTs, exact float32/float64
  BLAS matmul in W8A8 references, vectorized MoE routing/top-k classification,
  shared compare diagnostics, bulk GGUF metadata decoding, artifact digest
  deduplication, scenario deduplication, bounded process waiting, testcase
  role path-component validation, suite HTML escaping, binary fingerprint
  cache invalidation, and torch-safe metadata entry-point mocks.
- Bumped `INFERREF_VERSION` and `pyproject.toml` to `0.15.1`; updated
  `README.md`, `docs/index.md`, `docs/DISTRIBUTION.md`, `docs/AGENT_WORKFLOW.md`,
  `skills/inferref/`, and added `docs/releases/0.15.1.md`.

### Tests

- Added C++ expert-slice selftests for all MLX affine/microscaling schemes,
  both parameter-map overloads, byte-boundary offsets and negative cases.
- Added doctor capability schema/mock tests and real/fake MLX hierarchical
  `global_scale` tests; added packaging, `.gitignore`, Windows CMake consumer
  CI and spec-status regression tests; added F4/F6/F7 evaluation tests.

### Known limitations

- Unified `inferref agent evaluate` integration for `cpp_lut_q2_kernel`
  remains explicitly deferred to 0.16.0; the benchmark continues to run via
  adapter v0.3, alignment and `verify_patch`.
- On MLX builds where `quantized_matmul` lacks `global_scale` but
  `mx.dequantize` supports it, `frontends.mlx.capabilities.nvfp4_global_scale_matmul`
  reports `false` while hierarchical capture remains available via the
  dequantize reference path.
- F4 metadata preservation is key-aware and int-only; new alignment response
  metadata fields carrying integer lists must be added to the allowlist.

## 0.15.0 — 2026-12-24

Release adding the MLX microscaling floating-point family and first-class MoE
`QuantizedSwitchLinear` support across the Python core, C++ header-only
runtime, offline importer, built-in contracts and optional MLX frontend. Wire
formats, schema versions and existing contract versions are unchanged from
0.14.3.

### Added

- **MLX microscaling schemes**: `mlx-mxfp4/v1` (FP4 E2M1 codes with OCP E8M0
group-32 scales, `uint4` storage, `uint8` scale dtype), `mlx-mxfp8/v1` (FP8
E4M3 weights with E8M0 group-32 scales, `float8_e4m3fn` storage, `uint8` scale
dtype) and `mlx-nvfp4/v1` (FP4 E2M1 codes with FP8 E4M3 group-16 scales,
`uint4` storage, `float8_e4m3fn` scale dtype, optional scalar `float32`
`global_scale_value_id`). All require `per_group` granularity, exact
divisibility, no bias/zero-point/codebook/block shape, and fail closed on
E8M0 `0xFF`, FP8 E4M3 NaN, non-finite `global_scale`, invalid group size or
unknown scheme. `global_scale_value_id` is emitted only when set on
`mlx-nvfp4/v1`; existing descriptors stay byte-identical.
- **Reference math and helpers**: `FP4_E2M1_TABLE`, `decode_e8m0_scale`
(`0xFF` reject, `e == 0` exact `2**-127`), `dequantize_mlx_microscaling`
(bit-exact with MLX 0.33.0, including `inv = float32(global_scale / (448 * 6))`
and `fp4 * (scale * inv)` for nvfp4), six
`mlx_{mxfp4,mxfp8,nvfp4}_linear_w{4,8,4}a16{,_bf16}` helpers, matching
`linear_mlx_*_reference` aliases and lazy exports from
`inferref.quantization`.
- **6 linear microscaling contracts**: `linear/mlx-mxfp4-w4a16/v1`,
`linear/mlx-mxfp4-w4a16-bf16/v1`, `linear/mlx-mxfp8-w8a16/v1`,
`linear/mlx-mxfp8-w8a16-bf16/v1`, `linear/mlx-nvfp4-w4a16/v1` and
`linear/mlx-nvfp4-w4a16-bf16/v1`, plus capability tokens
`quantization/mlx-microscaling/v1`, `quantization/mlx-mxfp4/v1/per_group`,
`quantization/mlx-mxfp8/v1/per_group` and
`quantization/mlx-nvfp4/v1/per_group`.
- **18 MoE `QuantizedSwitchLinear` contracts**: 12 affine
`moe/mlx-switch-linear-affine-w{2,3,4,5,6,8}a16{,-bf16}/v1` and 6
microscaling `moe/mlx-switch-linear-{mxfp4-w4a16,mxfp8-w8a16,nvfp4-w4a16}{,-bf16}/v1`
contracts with feature `moe/mlx-switch-linear/v1`, plus
`switch_linear_mlx_reference` (sparse active-expert dequantization, broadcast
integer indices, optional per-expert float32 bias, single float16/bfloat16
output rounding). Built-in contracts increase from 33 to 57.
- **Offline microscaling importer**: `import_mlx_microscaling_weight` and
`import_mlx_microscaling_linear_testcase` accept raw NumPy arrays or
safetensors `<prefix>.weight` + `<prefix>.scales` (no `biases` required), write
`v0.4` testcases with native scale wire dtypes and optional nvfp4
`global_scale`, use stable origin `mlx-microscaling-importer[:prefix]` and
allocate distinct value IDs; lazy exports from `inferref.quantization` and
`inferref.quantization.importers`.
- **MLX frontend**: `compile_mlx_step_trace` captures `mxfp4`/`mxfp8`/`nvfp4`
`QuantizedLinear` and affine+microscaling `QuantizedSwitchLinear` leaves
(explicit `QuantizedSwitchLinear` class name; other duck-typed quantized
leaves must be rank-2 `QuantizedLinear`, so 3D duck-typed leaves fail closed;
3D `[experts, out_features, in_features]` weights with `axis=2`; every dynamic input preserved with weight
last; optional nvfp4 `global_scale`; no biases for microscaling; fail-closed
guards). `QuantizedEmbedding` remains affine-only.
- **C++ parity**: `quantization.hpp` adds `IsMlxMicroscalingScheme`/
`IsMlxMicroscaling()`, `has_global_scale`/`global_scale_value_id`, exact E8M0
decoding, `FP4_E2M1_TABLE`, nvfp4 `global_scale` arithmetic and parameter
validation; `testcase.hpp` validates microscaling parameters. Selftest adds
positive/negative cases and 6 new deterministic golden cases (110 total).

### Changed

- Bumped `INFERREF_VERSION` and `pyproject.toml` to `0.15.0`.
- Updated `README.md`, `docs/index.md`, `docs/DISTRIBUTION.md`,
  `docs/AGENT_WORKFLOW.md`, `skills/inferref/`, the 0.15 spec status/links,
  the 0.15 execution plan completion record, and added
  `docs/releases/0.15.0.md`.
- Kept existing affine/MoE contracts, descriptors and formats unchanged;
  unknown schemes and invalid microscaling inputs fail closed.

### Tests

- Added coverage for microscaling descriptor validation and serialization,
  E2M1/E8M0/FP8 math and edge cases, nvfp4 `global_scale`, all 6 linear
  contracts and aliases, C++ goldens/selftest and `testcase.hpp` validation,
  offline importer raw/safetensors/v0.4 paths, `switch_linear_mlx_reference`
  sparse active-expert behavior, all 18 MoE contracts, fake-MLX and real-MLX
  (`@pytest.mark.mlx`) `QuantizedLinear`/`QuantizedSwitchLinear` capture and
  parity.

### Known limitations

- MLX 0.33.0 `nn.QuantizedLinear.__call__` does not forward a module
  `global_scale` attribute to `quantized_matmul`; InferRef captures it and
  emits the spec/parameter, while forward parity is verified against direct
  `mx.quantized_matmul(..., global_scale=...)` / `mx.dequantize`.
- MLX 0.33.0 CPU `mx.gather_qmm` rejects `global_scale` (GPU-only), so nvfp4
  global_scale MoE parity uses a dequantize + gather/matmul forward path.
- MLX 0.33.0 has no `nn.QuantizedSwitchLinear`; the frontend recognizes only
  the explicit `QuantizedSwitchLinear` class name (checked by name via duck
  typing; duck-typed modules without that class name remain `QuantizedLinear`
  and 3D weights fail closed).
- E8M0 byte 254 (`2**127`) can overflow float32 for nonzero codes; the
  reference/C++ runtime fail closed while MLX yields `inf` (E8M0 `0xFF` is
  rejected as NaN everywhere).
- Built-in MoE contracts have inputs `("x", "indices", "weight")` and no bias
  input; `switch_linear_mlx_reference` accepts an optional unquantized float32
  bias. Real MLX `float8_e4m3fn` scales are stored as `U8` raw bytes in
  safetensors; selected `F8_E4M3` scale entries fail closed per frozen D5.
- `mlx-lm` `QuantizedSwitchLinear(global_scale=True)` uses per-expert
  `global_scale` shape `(E,)`, which fails closed because `mlx-nvfp4/v1`
  requires scalar `()`; `nn.quantize(..., mode="nvfp4")` on `mlx-lm` MoE sets
  `global_scale=None` and is captured. Unquantized `mlx_lm` `SwitchLinear` has
  no `bits`/`group_size`/`mode` and is not recognized as a switch-linear leaf
  (pre-existing behavior). Real-MLX M4 tests live in
  `tests/mlx/test_mlx_microscaling_integration.py` rather than extending
  `tests/mlx/test_frontend_mlx_integration.py`.

## 0.14.3 — 2026-12-19

Release completing the MLX affine family across the Python core, C++ header,
offline importer and optional MLX frontend. Wire formats and schema/contract
versions are unchanged from 0.14.2.

### Added

- **Full MLX affine bit-widths**: schemes `mlx-affine-uint2/v1`,
  `mlx-affine-uint3/v1`, `mlx-affine-uint4/v1`, `mlx-affine-uint5/v1`,
  `mlx-affine-uint6/v1` and `mlx-affine-uint8/v1` with storage mapping
  `uint2` packed for 2-bit, `uint4` packed for 4-bit, and `uint8` for
  3/5/6/8-bit. All schemes keep `per_group` only, `group_size` in
  `{32, 64, 128}` with exact divisibility, float `bias_value_id`, and
  `scale`/`bias` dtypes `float32`/`float16`/`bfloat16`. Code ranges are
  scheme-aware and fail closed for 3/5/6-bit (`q > 7`, `q > 31`, `q > 63`
  rejected in both Python and C++).
- **12 built-in contracts**: `linear/mlx-affine-w{2,3,4,5,6,8}a16/v1` and
  `linear/mlx-affine-w{2,3,4,5,6,8}a16-bf16/v1`, plus capability tokens
  `quantization/mlx-affine/v1` and
  `quantization/mlx-affine-uint{2,3,4,5,6,8}/v1/per_group`.
- **Reference helpers and aliases**: `mlx_affine_linear_w2a16`,
  `mlx_affine_linear_w3a16`, `mlx_affine_linear_w5a16`,
  `mlx_affine_linear_w6a16` and their `_bf16` variants, with matching
  `linear_mlx_affine_w{2,3,4,5,6,8}a16{,_bf16}_reference` aliases, all lazily
  exported from `inferref.quantization`.
- **C++ header parity**: `IsMlxAffine`, `MlxAffineMaxCode` (3/7/15/31/63/255),
  `ParseQuantizationSpec` storage table for all six schemes, `uint2` decoding
  and scheme-aware `uint8` code-range rejection in `DequantizeInputToFloat32`,
  plus extended quantization goldens and selftest negative cases.
- **Importer full bit-widths**: `unpack_mlx_uint32_weight` accepts
  `bits in {2, 3, 4, 5, 6, 8}` with LSB-first non-power-of-two bitstream
  decoding (3 bytes to eight 3-bit codes, 5 bytes to eight 5-bit codes, 3 bytes
  to four 6-bit codes) while keeping bounded chunked low-peak unpacking;
  `import_mlx_affine_weight` and `import_mlx_affine_linear_testcase` infer and
  validate `{2,3,4,5,6,8} × {32,64,128}` layouts and map exports to all 12
  contracts/helpers.
- **MLX frontend full bit-widths**: `QuantizedLinear`/`QuantizedEmbedding`
  leaves accept `bits in {2, 3, 4, 5, 6, 8}` and attach the matching scheme and
  storage dtype, with real-MLX parity across all widths.

### Changed

- **Importer inference ambiguity**: because layout inference now spans six bit
  widths, callers omitting both `bits` and `group_size` may now be ambiguous
  where two candidate pairs share the same `bits * group_size` product. 0.14.3
  adds new pairs such as 4-bit/g32 vs 2-bit/g64 and 3-bit/g64 vs 6-bit/g32
  (4-bit/g64 vs 8-bit/g32 already existed in 0.14.0). Ambiguous shapes fail
  closed with `QuantizationError`; pass explicit `bits`/`group_size` from
  `config.json`. In-repo callers pass explicit `bits`/`group_size`.
- **Single code-range source of truth**: `dequantize_mlx_affine` relies on the
  scheme-aware `QuantizationSpec.code_range` and no longer re-clamps the upper
  bound separately.

### Tests

- Added coverage for all six schemes/storage mappings, scheme-aware code-range
  rejection, 12 contracts and aliases, C++ goldens/selftest, non-power-of-two
  importer unpacking with partial chunk coverage, ambiguous `(bits, group_size)`
  inference, and fake/real-MLX frontend parity.

## 0.14.2 — 2026-12-19

Patch release hardening real-checkpoint integration and engine parity for the
0.14 MLX affine importer and frontend. Wire formats and schema/contract
versions are unchanged from 0.14.1.

### Fixed

- **Safetensors standard dtypes**: `read_safetensors` validates offsets, exact
  byte lengths and non-overlap for every standard safetensors dtype (`BOOL`,
  `U8`/`I8`/`F8_E5M2`/`F8_E4M3`, `I16`/`U16`/`F16`/`BF16`, `I32`/`U32`/`F32`,
  `I64`/`U64`/`F64`) while enforcing the supported selected-dtype set only on
  tensors actually selected. Unselected `I64`/`BOOL`/etc. tensors no longer
  break real `mlx-community/*` imports; unsupported selected dtypes and
  corrupt unselected offsets still fail closed. Returned arrays are owned
  writable copies.
- **Native parameter dtypes**: `import_mlx_affine_weight` and
  `import_mlx_affine_linear_testcase` preserve the native `float32`,
  `float16`, or `bfloat16` (uint16 carrier) wire dtype of `scales` and
  `biases` in `ImportedQuantization` and the saved `v0.4` TestCase, while
  still decoding to `float32` for finite validation and producing
  bit-identical reference outputs.
- **`trace_mlx_lm_step` without `mlx_lm`**: the helper no longer imports
  `mlx_lm`; it works on Windows `mlx-cpu` and anywhere a caller supplies a
  compatible model. `prompt_tokens` now requires 2D `[batch, seq_len]` arrays
  or nested integer sequences; 1D/empty Python sequences and non-2D arrays
  fail closed with `HierarchicalTraceError`. The `mlx-lm` extra remains
  macOS/Linux only because upstream `mlx_lm` imports POSIX-only `resource`.
- **Tied embeddings**: the MLX hierarchical tracer now intercepts callable
  `as_linear` on selected `Embedding`/`QuantizedEmbedding` modules, emitting a
  distinct leaf operator (`LMHead`, or `QuantizedLinear` when quantized) and
  `<embed_path>.as_linear` region span that reuses the embedding module's
  attached quantization descriptor/weight values, and restores the class patch
  afterwards.
- **MoE fail-closed**: multi-input quantized leaves (for example
  `QuantizedSwitchLinear(x, indices)`) and non-2D expert-stack weights now
  fail closed with `HierarchicalTraceError` instead of silently dropping extra
  inputs.
- **Bounded-memory unpack**: `unpack_mlx_uint32_weight` pre-allocates the
  `uint8` output and unpacks in bounded chunks (`_UNPACK_CHUNK_BYTES = 16 MiB`)
  to avoid the `8x` temporary `uint32` memory spike, with bit-identical
  results.
- **Consistent reference aliases**: added
  `linear_mlx_affine_w4a16_reference`,
  `linear_mlx_affine_w4a16_bf16_reference`,
  `linear_mlx_affine_w8a16_reference` and
  `linear_mlx_affine_w8a16_bf16_reference` as lazy-exported aliases for the
  existing `mlx_affine_linear_*` helpers.
- **Reference-mode guidance**: documented FP32 Mathematical Reference vs MLX
  Native Execution Reference semantics and tolerance calibration for fused
  FP16/BF16 dequant + FP32 DPAS kernels in the 0.14 MLX affine contract §12.

### Tests

- Added fake-MLX unit regressions for `trace_mlx_lm_step` without `mlx_lm`,
  2D token validation, tied `embed_tokens.as_linear` capture/restoration, and
  MoE multi-input/non-2D fail-closed behavior; real-MLX integration coverage
  for `trace_mlx_lm_step` on Windows; importer tests for standard safetensors
  dtypes, native parameter dtypes, and chunked unpack; alias identity checks.

## 0.14.1 — 2026-12-19

Patch release hardening the 0.14.0 MLX frontend and packaging. Wire formats
and schema/contract versions are unchanged from 0.14.0.

### Fixed

- `mlx-lm` optional dependencies now target macOS and Linux only, matching
  `trace_mlx_lm_step`'s platform contract (upstream `mlx_lm` cannot import on
  Windows because it imports the POSIX-only `resource` module). The `mlx`
  extra still targets macOS, Linux and Windows (with explicit `mlx-cpu` on
  Windows).
- `compile_mlx_step_trace(..., granularity="module")` is now effective: it
  captures `WholeModel` plus flat leaf modules only and skips intermediate
  `TransformerBlock`/`Attention`/`MLP` container spans, while
  `granularity="region"` keeps the nested region hierarchy.
- `_ModuleDispatcher` now dispatches only when `type(module) is cls`, so a
  subclass calling `super().__call__` is not captured a second time through
  the patched base-class dispatcher when both base and subclass are selected.
- `_bfloat16_uint16` explicitly evaluates the lazy `view(uint16)` array with
  `mx.eval` before converting it to numpy.

### Tests

- Added a packaging metadata test asserting the `mlx` and `mlx-lm` platform
  markers, plus fake-MLX regression tests for region/module granularity,
  re-entrant subclass dispatch and bfloat16 view evaluation.

## 0.14.0 — 2026-12-19

0.14.0 adds MLX affine 4-bit/8-bit quantization support across the Python
reference, built-in contracts and C++ header, an offline MLX importer, an
optional module/region-level MLX frontend with doctor diagnostics, and
`evaluation_mcp.py` alignment/verification tool parity. Wire formats and
schema versions are unchanged from 0.13.2.

### Added

- MLX affine quantization schemes `mlx-affine-uint4/v1` and
  `mlx-affine-uint8/v1` (`w = q * scale + bias`): `uint4`/`uint8` storage,
  `per_group` granularity only, `group_size` in `{32, 64, 128}` with exact
  divisibility, float `bias_value_id`, `scale`/`bias` dtypes `float32`,
  `float16` or `bfloat16` (uint16 carrier), and fail-closed rejection of
  `zero_point_value_id`, codebook fields or `block_shape`. Non-MLX serialized
  descriptors remain byte-identical; `bias_value_id` is emitted only for MLX.
- Four built-in contracts `linear/mlx-affine-w4a16/v1`,
  `linear/mlx-affine-w4a16-bf16/v1`, `linear/mlx-affine-w8a16/v1` and
  `linear/mlx-affine-w8a16-bf16/v1`, plus capability tokens
  `quantization/mlx-affine/v1`, `quantization/mlx-affine-uint4/v1/per_group`
  and `quantization/mlx-affine-uint8/v1/per_group`.
- Python reference helpers `dequantize_mlx_affine`,
  `mlx_affine_linear_w4a16`, `mlx_affine_linear_w4a16_bf16`,
  `mlx_affine_linear_w8a16` and `mlx_affine_linear_w8a16_bf16`, with lazy
  exports from `inferref.quantization`.
- C++ header parity: `QuantizationSpec` `has_bias`/`bias_value_id`,
  `IsMlxAffine`, `ParseQuantizationSpec` validation, bit-exact
  `DequantizeInputToFloat32` against Python goldens, and the narrow MLX
  dependency branch in `testcase.hpp`.
- Offline numpy-only MLX affine importer in
  `inferref.quantization.importers.mlx` (`unpack_mlx_uint32_weight`,
  `import_mlx_affine_weight`, `import_mlx_affine_linear_testcase`) with a
  minimal numpy/stdlib `read_safetensors` reader and lazy exports from
  `inferref.quantization`. Explicit `bits`/`group_size` are required when the
  packed/scales shapes are ambiguous; testcase origin is stable
  (`mlx-affine-importer[:prefix]`) with a v0.4 testcase.
- Optional `inferref[mlx]` and `inferref[mlx-lm]` extras (Python >= 3.11;
  core remains >= 3.10) with platform-aware MLX backends.
- `inferref.frontend.mlx`: `compile_mlx_step_trace` (module/region-level
  synthetic `mlx.<kind>.module` operators, nested regions, `mx.eval`
  boundaries, bfloat16 uint16 preservation, automatic `QuantizedLinear`/
  `QuantizedEmbedding` affine attachment, quantized trace `format_version`
  `1.0` vs plain `0.1`) and guarded `trace_mlx_lm_step`.
- `inferref doctor --frontend {auto,pytorch,mlx,all}`, `--device metal`, and an
  additive `frontends` JSON section with MLX backend and backend-missing
  diagnostics.
- `evaluation_mcp.py` parity with 12 tools (3 core + 9 alignment/verify),
  opaque `eval://alignment/{trace,adapter,scenario,session}` URIs, optional
  benchmark `alignment` block (`trace`, `adapter`, optional `scenario`,
  `session_name`), host-path/payload response scrubbing, single-testcase
  structured errors, and audit state-machine validation.

### Changed

- Bumped `INFERREF_VERSION` and `pyproject.toml` to `0.14.0`.
- Updated `README.md`, `docs/index.md`, `docs/DISTRIBUTION.md`,
  `docs/AGENT_WORKFLOW.md`, `skills/inferref/`, and added
  `docs/releases/0.14.0.md` for the 0.14.0 surface, including the 12-tool
  evaluation MCP proxy and MLX affine/frontend documentation.
- Extended `tests/core/test_doc_entrypoint_parity.py` to check the 12
  evaluation MCP tools, 25 built-in contracts (including MLX affine), and the
  current version/release-notes parity.

### Fixed

- Closed the 0.13 `evaluation_mcp.py` tool-parity gap by exposing alignment
  and patch-verification tools through the blind-oracle proxy.
- Corrected stale documentation that claimed the evaluation proxy exposes
  only three tools and no alignment tools.
- Single-testcase evaluation benchmarks now return clean structured errors
  (`alignment_unavailable` / `required_tool_sequence`) for alignment tools.

## 0.13.2 — 2026-12-17

0.13.2 aligns CLI, package exports, documentation and the Agent skill with the
0.13 surface and adds a parity gate to prevent future drift. Wire formats and
ABI versions are unchanged from 0.13.1.

### Added

- `inferref align verify-patch <session> [--rebuild] [--no-neighbors] [--adapter <path>] [--json]`
  delegating to `inferref.agent.service.verify_patch`, with the same
  binary-fingerprint, unchanged-binary warning, and delta/regression semantics
  as MCP `inferref_verify_patch`.
- Lazy re-exports of the offline quantization importers
  (`ImportedQuantization`, `GGUFModel`, `GGUFTensorInfo`, `parse_gguf`,
  `import_gguf`, `import_awq`, `import_gptq`, `import_torchao`) from
  `inferref.quantization` while keeping the package import stdlib-only until an
  importer attribute is accessed.
- `tests/core/test_doc_entrypoint_parity.py` gate checking MCP tool names,
  built-in contract IDs, adapter/evaluation/attestation version references,
  `inferref align verify-patch` documentation, and README absolute links.

### Changed

- Brought `skills/inferref/` and `docs/AGENT_WORKFLOW.md` up to 0.13.x:
  Alignment Session v0.2 (`--scenario`), 2D narrowing, diagnostic
  fingerprints, Adapter v0.3 (`binary_paths`/`build`), all 15 MCP tools,
  `inferref_verify_patch`, Evaluation v0.3 flags/Attestation 0.6, and the
  current contract/quantization reference.
- Updated `README.md` and `docs/index.md` to remove stale 0.12.x / Attestation
  v0.5 framing and link the 0.13 alignment, quantization, importer and MoE/GDN
  specifications directly.

## 0.13.1 — 2026-12-17

0.13.1 closes real-checkpoint importer ambiguity and hardens packed C++
validation without changing existing 0.13.0 trace, testcase or adapter formats.

### Fixed

- `import_awq` now requires an explicit `pack_order` (`"awq_gemm"` or
  `"linear"`). `awq_gemm` applies the AutoAWQ GEMM interleaved nibble inverse
  order `[0, 4, 1, 5, 2, 6, 3, 7]` to both `qweight` and `qzeros`, preventing
  silent output-channel misalignment on real AutoAWQ checkpoints; `linear`
  preserves the sequential synthetic layout.
- `import_gptq` now requires an explicit `gptq_version` (`1` or `2`). Version 2
  reads raw zero points; version 1 adds the stored `+1` offset and fails closed
  if the result exceeds the uint4 range.
- AWQ and GPTQ importers accept `bfloat16` scales carried as `uint16` bit
  patterns and decode them to owned float32 parameters.
- C++ `IRTensor::AsFloat32()` now validates the packed tail mask for in-memory
  int2/uint2/int4/uint4 tensors, matching file load/save behavior and rejecting
  non-zero unused high bits instead of silently ignoring them.

## 0.13.0 — 2026-12-17

0.13.0 expands quantization coverage and the closed-loop Agent/alignment
infrastructure. Wave 1 adds quantized KV-cache contracts, 2-bit/LUT
quantization and the matching C++ reader ABI.

### Added

- Quantized KV-cache contracts `kv-cache/quantized-append/v1` and
  `attention/sdpa-gqa-quant-kv/v1`, with numpy-only reference arithmetic,
  GQA head expansion, optional mask/scale, and the
  `quantization/kv-cache/v1` preflight feature.
- Minimal `scaled-fp8-e4m3fn/v1` quantization descriptor with
  per-tensor/per-axis/per-group scales, including C++ bit-exact
  dequantization.
- Scenario drift tracking for reference-vs-quantized KV trajectories,
  recording per-step cosine similarity, max absolute error and L2 drift.
- Frozen `.irtensor` wire codes `int2` (20) and `uint2` (21), LSB-first
  sub-byte packing, and `lut-q2/v1`/`lut-q4/v1` codebook quantization with
  `linear/lut-q2-w2a16/v1` and `linear/lut-q2-w2a16-bf16/v1` contracts.
- C++ `Testcase::Load`/`DequantizeInputToFloat32` support and deterministic
  Python/C++ float32 bit-pattern goldens for LUT, scaled FP8 and KV-shaped
  quantized inputs.
- Alignment Session v0.2 with scenario-backed Step x Layer narrowing, temporal
  and spatial midpoint probes, carried-state hashing, and content-addressed
  minimal testcase materialization; v0.1 sessions remain readable.
- Engine Adapter v0.3 with optional `binary_paths` composite SHA-256
  fingerprinting, automatic binary engine-identity binding, and an opt-in
  shell-free `build` hook; v0.1/v0.2 adapters remain readable.
- High-level MCP `inferref_verify_patch` tool with opt-in rebuild, unchanged-
  binary warning, neighbor boundary verification and structured delta/
  regression reporting.
- Deterministic numpy-only diagnostic fingerprints attached to full-mode
  compare/MCP outputs (`nan_inf_propagation`, `sign_inversion`,
  `group_boundary_periodic`, `single_slice_localized`, `tail_padding_only`,
  `uniform_scale_drift`), with confidence and slice evidence and strict
  omission from `status_only` responses.
- MoE `moe/topk-route-combine/v1` and Gated DeltaNet
  `recurrence/gated-deltanet/v1` contracts, pure-numpy reference helpers, and
  the built-in `topk/index-set/v1` comparator with routing-flip coordinates
  and near-tie logit margins.
- Semantic module/source detectors for `SparseMoeBlock`, `Qwen3MoeSparseMoeBlock`,
  `topk`, `GatedDeltaNet`, `chunk_gated_delta_rule` and
  `recurrent_gated_delta_rule`, plus a deterministic SDPA + GDN + MoE hybrid
  fixture with contract-bound extraction and injected-bug tests.
- `scaled-fp8-e5m2/v1` and rank-2 `per_block`/`block_shape` scaled FP8
  descriptors with `linear/scaled-fp8/v1`, plus the
  `linear/w8a8-int32-accum-bias/v1` contract and reference with float32 bias
  added after the scale epilogue.
- C++ `Testcase::Load`/`DequantizeInputToFloat32` scaled FP8 support for
  E4M3FN/E5M2 across all four granularities, with 12 new deterministic
  Python/C++ float32 bit-pattern goldens while preserving the existing 26.
- Read-only, numpy-only offline quantization importers for GGUF (`Q8_0`,
  `Q4_0`, `Q4_1`, `Q4_K`, `Q2_K`), AWQ/GPTQ 4-bit packed tensors and TorchAO
  affine INT8/INT4 state dicts, with fail-closed profile validation and no
  Torch or third-party runtime dependency.
- Evaluation v0.3 and Attestation 0.6 with three arms
  (`inferref_full`, `inferref_status_only`, `no_inferref`), `--repeats` and
  `--randomize-order`, per-cell pass-rate/median/IQR aggregates, a sealed
  CLI checker for `no_inferref`, and verifiable canonical attestation digests;
  report 0.2 and attestation 0.5 remain readable.
- Three non-saturated Python evaluation benchmarks:
  `quant_kv_decode_drift` (INT8 KV append + GQA decode diverging at decode
  step 5), `moe_topk_dispatch_stride` (expert-offset bug only for
  `num_experts > 4` and `top_k >= 2`), and `deep_layer_2d_narrow` (8-step x
  16-layer conditional decode-only layer bug with 2D alignment narrowing).
- Native C++ `cpp_lut_q2_kernel` repair benchmark with a header-only harness,
  a v0.3 adapter declaring `binary_paths` and opt-in `build`, deterministic
  visible/holdout LUT-Q2 testcases, and `verify_patch` stale-binary rebuild
  coverage; it is driven through adapter v0.3/alignment rather than
  `inferref agent evaluate`.

### Fixed

- Windows engine, build, evaluation, and Agent child processes are created
  suspended, attached to the kill-on-close job object, and only then resumed,
  closing the race where a fast child could spawn an untracked descendant
  before job assignment.
- Qwen3.5 hybrid-cache regression coverage accepts newer `transformers`
  releases that mutate an additional conv-state storage or record more than one
  storage mutation per state-cache update, while still enforcing truthful
  version transitions.

## 0.12.2 — 2026-11-13

Patch release that refreshes the PyPI project page and install metadata. There
are no wire-format, artifact-format or runtime behavior changes.

### Changed

- README links are absolute GitHub URLs, so documentation, changelog, examples
  and release links work from the PyPI project page instead of resolving under
  `pypi.org`.
- Added PyPI classifiers and project URLs for Python versions, license,
  documentation, repository and issue tracking.
- Install hints use cross-platform double quotes (`pip install "inferref[torch]"`,
  `pip install "inferref[agent]"`); `inferref doctor` now points to the `torch`
  extra when PyTorch is absent.
- The distribution install check runs `inferref doctor --json` after installing
  each artifact, covering CLI startup and runtime discovery.

## 0.12.1 — 2026-11-13

0.12.1 adds the Agent repair evaluation surface and hardens alignment preflight
and batch execution. It is published to PyPI and as a GitHub Release with the
C++ SDK, Agent skill and checksums.

### Added

- PyPI/TestPyPI distribution is Python-only; the header-only C++ SDK and Agent
  skill are separate GitHub Release assets with checksums. The source
  distribution now contains only the Python package and build metadata.
- Agent evaluation benchmarks `nf4_block_scale_offset` (flat NF4 block scales
  crossing row boundaries) and `kv_cache_index_stride` (indexed KV-cache write
  at the wrong decode position), each with visible and hidden holdout cases and
  deterministic fake-Agent repair coverage.
- `inferref agent evaluate --diagnostic-mode {full,status_only}`. `status_only`
  reduces MCP context/execution responses to PASS/FAIL, artifact names, output
  role names, and execution status without tensor metrics, element coordinates,
  shapes, or execution logs while preserving the sealed audit state machine and
  attestation binding.
- `inferref agent evaluate --codex-config <json>` and `--codex-model <model>` for
  an isolated Codex gateway. The JSON object is converted to Codex `-c`
  overrides without a shell, so `--ignore-user-config` can remain in force; the
  public argv policy records override keys, not their values.

### Fixed

- `inferref_context` reports actual input dtypes for non-float tensors (uint8
  NF4 codes, int32 group size and KV index) instead of hard-coding float32.
- The new Agent benchmark tasks no longer reveal their root cause. The KV
  benchmark uses a cache-layout ambiguity, with a two-head holdout that fails
  the baseline and passes the repaired engine.
- `status_only` includes output role names without exposing metrics or
  coordinates.
- Agent `argv_policy` binds the selected `diagnostic_mode`, so full and
  status-only runs have distinct public policy digests.
- `AlignmentRunner` preflights quantized and per-contract requirements against
  the extracted testcase, handles executor `unsupported` results without an
  `output` key, and no longer leaves empty prepared run directories.
- Scaffolded runtime-bridge projects parse `--batch-manifest` and call
  `RunBridgeBatch`; the skill CLI reference includes `--diagnostic-mode`.

## 0.12.0 — 2026-10-22

0.12.0 completes the P0 infrastructure milestones M1–M3: native C++ consumption of
quantized testcases, execution-grade low-bit hardware contracts, and
hierarchical whole-model alignment with batch execution. M4 (multi-bug Agent
benchmark and `--diagnostic-mode`) is P1 and is deferred to 0.12.x.

### Added

- C++ testcase `0.4` reader and quantization parameter ABI: `Testcase::Load`
  accepts `0.1`–`0.4`, parses the top-level `quantization_parameters` list by
  `value_id`, validates `QuantizationSpec` (`scheme`, `granularity`, nullable
  `axis`/`group_size`/`zero_point_value_id`, NF4-only `codebook`), and fails
  closed on path traversal, missing or duplicate parameters, header/manifest
  mismatch, missing scale/zero-point/codebook references, and unreferenced
  parameters. `DequantizeInputToFloat32` reproduces the Python reference
  bit-for-bit for `affine-int8/v1`, `affine-int4/v1`, `affine-uint4/v1` and
  `nf4/v1`; committed Python/C++ goldens compare float32 bit patterns, not
  tolerances. No Python or numpy dependency is added to the C++ reader.
- Runtime bridge quantized dispatch: `DebugInvokeEx`/`RunBridge` receive
  `const Testcase &` so an adapter can query `HasInputQuantization`,
  `InputQuantization` and `QuantizationParameter`. A legacy two-argument bridge
  that receives a `0.4` testcase exits with `kBridgeUnsupportedQuantization` and
  a diagnostic instead of silently ignoring scales. The adapter scaffolder emits
  the same queries for `0.4` testcases and derives `capabilities.features` from
  the testcase requirements.
- Hardware quantization contracts `linear/affine-int8-bias/v1`,
  `linear/affine-w4a16-bf16/v1` and `linear/nf4-w4a16-bf16/v1` (float32
  dequantization and accumulation with a single nearest-even bfloat16 output
  conversion), plus the core region contracts `swiglu/mlp/v1` and
  `attention/sdpa-gqa/v1` with shape, dtype, rank and `heads % kv_heads`
  validation.
- `linear/w8a8-int32-accum/v1`: int8 activations and weights with exact int32
  accumulation per reduction group, float32 scale epilogue, no bias in v1,
  explicit overflow rejection, and a numpy-only reference validated against an
  independent integer oracle.
- W8A8 adapter feature `quantization/w8a8-int32-accum/v1` merged into derived
  requirements. Adapter preflight fails closed before launch when an adapter
  declares the contract but omits the W8A8 token, including adapters that
  provide no per-contract capabilities.
- Hierarchical step trace: `compile_step_trace` records one prefill/decode step,
  every decoder layer, each sub-block (`input_layernorm`, `self_attn`,
  `post_attention_layernorm`, `mlp`) and the leaf projections as deterministically
  ordered nested regions inside a single `TracePackage`, with optional explicit
  quantization descriptors on leaf projections.
- Serial-prefix binary-search narrowing with the deterministic reason
  `"binary search midpoint of failing serial chain"`; a single faulty layer in a
  28-layer chain is isolated within the documented evaluation bound instead of
  one evaluation per layer.
- C++ batch manifest (`inferref-batch` `1.0`, `--batch-manifest`): ordered
  `{id, testcase_dir, output_dir}` items execute in one bridge process, each
  item writes its own `manifest.json`, and `batch-results.json` records every
  outcome. A failing item is recorded and the batch continues; the process
  exits non-zero at the end.
- Adapter capability `batch_execution`, the `execute_adapter_batch` helper and
  the `AlignmentRunner` batch path: `run(limit=K)` executes `K > 1` candidates
  in one adapter launch when the adapter declares the feature, and otherwise
  falls back to sequential execution with an explicit diagnostic.

### Fixed

- Guard the batch alignment path with the same quantized-comparison validation
  as sequential execution. An unevaluable comparator now aborts before launch
  and is reported as an error without false `fail` evidence.
- Map batch results by request order so duplicate boundary ids cannot share a
  run record or output directory, and honor `first_failure` overrides.

### Compatibility

- Trace IR (`0.1`/`1.0`), `.irtensor` formats 1/2, testcase versions `0.1`–`0.4`
  and Engine Adapter `0.2` are wire-compatible with 0.11.0; the new capability
  tokens are additive.
- The C++ testcase reader now accepts `0.4`. A native adapter that only
  implements the legacy two-argument bridge must keep rejecting quantized
  testcases; the bridge reports `kBridgeUnsupportedQuantization` rather than
  dropping quantization metadata.
- `linear/affine-w4a16/v1` and `linear/nf4-w4a16/v1` remain float16-activation
  contracts. bfloat16 activations and outputs require the new `*-bf16/v1` IDs.
- `linear/w8a8-int32-accum/v1` is an integer-dot-product contract, not
  `linear/affine-int8/v1`. An adapter must declare the W8A8 token together with
  the granularity tokens it implements; an adapter that declares only the
  contract no longer inherits adapter-wide capabilities and is rejected during
  preflight.
- Batch execution is opt-in and used only for `K > 1`. One process emits every
  item's artifacts, so an adapter's per-testcase timeout and artifact budget
  apply per item; `execute_adapter_batch` accepts an explicit batch timeout.

### Known limits

- **Serial-prefix only.** The binary-search evaluation bound assumes a runner
  that fails a serial prefix of a failing chain, as specified in
  [SPEC §7.2](docs/spec/InferRef_0.12_Core_Infrastructure.md). With a
  containment-only runner, which fails only the exact faulty child region, a
  passing midpoint is not a valid prefix bound and the bound must not be
  generalized.
- **M4 deferred to 0.12.x.** The multi-bug Agent benchmark cases
  (`nf4_block_scale_offset`, `kv_cache_index_stride`) and
  `inferref agent evaluate --diagnostic-mode` are not part of 0.12.0.
- Linux and remote CI passed for 0.12.0: CircleCI **16/16** branch jobs and
  **7/7** `v0.12.0` tag-qualification jobs, plus the GitHub Actions Ubuntu
  package build. The tag and GitHub Release carry the wheel/sdist; PyPI was not
  published. See the [0.12.0 release notes](docs/releases/0.12.0.md).

## 0.11.0 — 2026-09-21

### Added

- Whole-model causal autoregressive generation scenario compilation and multi-step
  alignment workflow (`examples/quantization/qualify_whole_model_generation.py`),
  verifying prompt prefill and autoregressive decode steps as self-contained testcases
  and InferRef Scenario v0.1.
- Intel Arc A770 GPU (Level Zero / SYCL) end-to-end execution qualification with
  Aila Qwen3 NF4 engine adapter, verifying 100% token sequence parity across multi-step
  generation, cosine similarity > 0.9998, `inferref-sycl-device` v0.1 device evidence,
  bug injection detection, and Alignment Orchestrator verification (`session_verified`).
- Robust UTF-8 with BOM (`utf-8-sig`) decoding for engine adapter JSON manifests.


## 0.11.0rc1 — 2026-09-18

Prerelease for CPU quantization artifact/reference workflows. Whole-model
generation, GPU execution and vendor fused-kernel correctness are not qualified.

### Added

- Native `float8_e4m3fn` and `float8_e5m2` tensor payloads (append-only wire codes
  16/17), numpy-only software decoding, C++ reader support, and PyTorch capture
  coverage. Exact numerical comparison is the default; this is not a scaled
  quantization contract, and existing adapters do not gain FP8 kernel support.
- Exhaustive FP8 encoding tests and Python/C++ binary roundtrip checks in CI.
- Standalone affine INT8 quantization descriptors, numpy-only per-tensor/
  per-axis/per-group reference arithmetic, float32 Linear evaluation, and
  dependency-sensitive fingerprints.
- Quantized trace 1.0 / testcase 0.4 integration, standalone parameter extraction,
  scheme/granularity-aware adapter preflight, and the `linear/affine-int8/v1`
  contract with an independent numpy adapter and Agent/Suite/Alignment coverage.
- Quantized trace comparison defaults to each side's own dequantized values;
  `compare --quantization-mode raw_codes` explicitly selects raw-code comparison.
  Testcase quantized reference outputs require float32 engine outputs.
- Packed INT4/UINT4 (codes 18/19, tensor format 2), bit/payload-size helpers,
  low-nibble-first canonical packing, C++ decode/write support and wire goldens.
- Explicit affine W4A16 and NF4 W4A16 contracts with float32 accumulation and
  final float16 rounding. NF4 carries its codebook and block scales as immutable
  tensor dependencies. A pinned bitsandbytes 0.48.2 non-nested uint8/float16,
  blocksize-64 host profile importer converts high-nibble-first source packing;
  unknown/incomplete/nested states are rejected.
- Separate bitsandbytes 0.50.1 QuantState object/host-projection bridge, with
  one-level double-quantized scale expansion and explicit float16/bfloat16/
  float32 source-output rounding. A read-only safetensors audit compares real
  weights with the actual bitsandbytes CPU runtime and exports a portable case.
  The old 0.48.2 flat profile remains unchanged; core decoding stays numpy-only.

### Fixed

- Restore trace-vs-trace CLI comparison; apply numeric comparison configuration
  and reject custom testcase-only comparators with a structured JSON usage error.
- Keep automatic alignment execution consistent with adapter-aware planning.
- Provide a ready-to-run alias-aware adapter for the README Agent example.
- Separate suite execution failures from unsupported exit-policy rejections.
- Preserve rank-0 array shape in the `write_array` convenience writer.
- Bind quantized trace identity to code/parameter bytes, recheck long-lived
  alignment runners before testcase reuse, and skip source-blocked candidates.
- Include explicit quantization descriptors in operator dedup signatures so
  identically shaped UINT4 tensors with affine and NF4 semantics stay distinct.

### Compatibility

- Suite run reports now use format version **0.3**. `counts.failed` counts actual
  failures/errors, not unsupported-only rejections. Use `counts.rejected` for the
  old policy-rejection count, or `accepted` for a CI gate. `counts.partial` counts
  scenarios containing only passing and unsupported steps. Exit codes are unchanged.
- Rendered suite report JSON uses version **0.2** and records
  `source_run_format_version`; old suite run versions 0.1/0.2 remain readable.
- Plain trace/testcase writer defaults and adapter/suite manifest schemas remain
  unchanged. Explicit quantized artifacts require trace 1.0 or testcase 0.4;
  older readers reject these versions. Future trace 1.x minors are not implicitly
  accepted. FP8 extends the dtype table; old readers reject its new dtype codes.
- Legacy formats reject core `quantization` metadata. Adapters must explicitly
  declare scheme/granularity features; legacy undeclared adapters fail closed.
  The C++ testcase reader continues to reject quantized testcase 0.4.
- Byte-addressable tensor writers retain format 1; packed dtypes require format
  2. `dtype_itemsize` rejects sub-byte types; use `dtype_payload_nbytes` instead.
  Python packed TensorView data is unpacked logical codes; C++ data remains
  packed bytes. Neither frontend auto-capture nor hardware low-bit kernels are
  implied by the new reader and reference support.

### Documentation and distribution

- Add documentation and contribution entry points, native dtype limitations,
  an inline typing marker, and distribution build/release-asset checks.
- PyPI publication still requires maintainer ownership and an explicit publishing
  decision; no PyPI release is implied by these changes.

## 0.10.0 — 2026-09-04

- Add Alignment Orchestrator sessions, boundary planning, immutable evidence,
  fixture tracking, first-divergence narrowing, and JSON/Markdown reporting.
- Expose alignment through the CLI, Agent API, and MCP.
- Resolve trusted symlinked engine executables on POSIX.

[Release](https://github.com/Blackwood416/InferRef/releases/tag/v0.10.0)

## Earlier releases

See [GitHub releases](https://github.com/Blackwood416/InferRef/releases) and
[the dated development records](docs/dev/status/README.md). This changelog does
not retroactively claim complete coverage of pre-0.10 changes.
