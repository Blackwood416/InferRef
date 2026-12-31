# InferRef

[![CircleCI](https://dl.circleci.com/status-badge/img/circleci/PuMzCg2wMRTLmqJJN1tfGW/9g5ZmC1DWg3UfH9Eu8AKTb/tree/main.svg?style=svg)](https://dl.circleci.com/status-badge/redirect/circleci/PuMzCg2wMRTLmqJJN1tfGW/9g5ZmC1DWg3UfH9Eu8AKTb/tree/main)
[![PyPI](https://img.shields.io/pypi/v/inferref.svg)](https://pypi.org/project/inferref/)
[![Python](https://img.shields.io/pypi/pyversions/inferref.svg)](https://pypi.org/project/inferref/)

Reference execution tracing, testcase extraction, and numerical comparison for inference engine
development.

[Documentation](https://github.com/Blackwood416/InferRef/blob/main/docs/index.md) · [Changelog](https://github.com/Blackwood416/InferRef/blob/main/CHANGELOG.md) · [Contributing](https://github.com/Blackwood416/InferRef/blob/main/CONTRIBUTING.md)

InferRef turns a PyTorch model execution into a **stable, machine-readable reference specification**
that a custom inference engine (CUDA / SYCL / ROCm / CPU) can be validated against — without the
engine side needing PyTorch, or Python at all.

Check the local frontend and accelerator before tracing:

```bash
inferref doctor                 # inventory the installation
inferref doctor --device xpu    # require an Intel XPU and test host capture
inferref doctor --device cuda   # require CUDA/ROCm-as-CUDA
inferref doctor --device metal  # require an Apple Metal backend (MLX)
inferref doctor --frontend mlx  # require the optional MLX frontend
inferref doctor --verify-plugins # explicitly import and validate detector plugins
```

Trace execution device metadata is inferred from the tensors observed at
runtime. `--device` remains available as an explicit manifest override.

Run a reusable testcase suite against an engine adapter:

```bash
inferref suite validate suite.json
inferref suite run suite.json --adapter sycl.adapter.json --adapter cpu.adapter.json --runs-dir runs/
inferref suite report runs/inferref-suite-run.json --output report.html
```

Engine Adapter v0.3 declares its target device, dtypes, rank and effect support,
and adds optional `binary_paths` composite SHA-256 fingerprinting plus an
opt-in shell-free `build` hook. Adapter v0.1/v0.2 remain readable.
Testcase v0.2 records matching derived requirements, allowing InferRef to
return `unsupported` before starting an incompatible engine. Legacy 0.1
adapters and testcases remain readable.

InferRef 0.5 also includes an optional native C++/SYCL engine and a deterministic
XPU corpus. It reads `.irtensor` directly and has no Python/PyTorch engine-side
dependency. See [the Windows XPU/SYCL gate](https://github.com/Blackwood416/InferRef/blob/main/docs/xpu-sycl.md).

```text
Model → Reference Trace → Trace IR → Testcase → Engine → Compare → First Divergence
```

Implements [InferRef_SPEC.md](https://github.com/Blackwood416/InferRef/blob/main/docs/spec/InferRef_SPEC.md) §62 (MVP scope) and
[InferRef_Trace_IR_v0.1.md](https://github.com/Blackwood416/InferRef/blob/main/docs/spec/InferRef_Trace_IR_v0.1.md).

## Install

InferRef 0.15.1 is the current release. InferRef is available on
[PyPI](https://pypi.org/project/inferref/) for Python
3.10 or newer:

```bash
pip install inferref
```

The core package — Trace IR reader, `.irtensor` codec, comparator, testcase extraction, region
tools, and the `inspect`/`analyze`/`compare`/`validate` CLI commands — depends on **numpy only**.
Install the tracing frontend separately:

```bash
pip install "inferref[torch]"        # tracing frontend
pip install "inferref[hf]"          # PyTorch + Hugging Face transformers
pip install "inferref[qwen35]"      # PyTorch + transformers>=5.14.1 for Qwen3.5
pip install "inferref[agent]"       # MCP server for Agent integration
pip install "inferref[mlx]"         # optional MLX module/region frontend
pip install "inferref[mlx-lm]"      # MLX frontend + upstream mlx-lm (macOS/Linux only)
```

The `mlx` extra requires Python 3.11 or newer while the core package remains
Python 3.10 or newer. The `mlx` extra selects the platform backend: on macOS
Apple Silicon `mlx` uses Metal; on Linux `mlx[cpu]` is installed (CUDA users
can add `mlx[cuda12]` or `mlx[cuda13]` separately); on Windows it installs
`mlx` together with the explicit `mlx-cpu` backend because the upstream `mlx`
wrapper does not pull `mlx-cpu` automatically there. The `mlx-lm` extra is
available on macOS and Linux only because upstream `mlx_lm` imports the
POSIX-only `resource` module and cannot load on native Windows. Since 0.14.2
`trace_mlx_lm_step` does not import `mlx_lm`, so it also works on Windows
`mlx-cpu` when you pass a compatible model directly.

PyTorch is required solely for the tracing frontend. This is enforced by the test suite: a
subprocess blocks `import torch` outright and then loads a trace, decodes payloads, extracts a
testcase and runs a comparison (Trace IR §57 acceptance criterion 10).

For development from a source checkout:

```bash
uv pip install -e ".[torch,dev]"
```

The PyPI package is Python-only. The header-only C++ SDK and Agent skill are
attached to each [GitHub Release](https://github.com/Blackwood416/InferRef/releases)
as separate archives with `SHA256SUMS`.

## Quick start

For source tags, local wheel/sdist builds, and the C++/skill release assets, see
[distribution](https://github.com/Blackwood416/InferRef/blob/main/docs/DISTRIBUTION.md).
The `examples/` scripts referenced below are in the source repository, not in
the PyPI wheel or sdist.

### Current dtype and quantization limits

The Trace IR represents `bool`, signed/unsigned 8/16/32/64-bit integers,
`float16`, `bfloat16`, `float32`, `float64`, `complex64`, and `complex128`.
The 0.13.x, 0.14.x and 0.15.x lines support native `float8_e4m3fn` and `float8_e5m2` payloads
with numpy-only and dependency-free C++ decoding. FP8 comparison uses decoded
values with exact tolerances by default; adapters must explicitly declare the
exact FP8 dtype. FNUZ variants are not supported.

0.13 quantization capabilities include:

- packed INT4/UINT4 and frozen `int2`/`uint2` wire codes (20/21) with LSB-first
  packing, plus `lut-q2/v1` and `lut-q4/v1` codebook quantization;
- `scaled-fp8-e4m3fn/v1` and `scaled-fp8-e5m2/v1` descriptors including 2D
  `per_block`/`block_shape` scales and `linear/scaled-fp8/v1`;
- quantized KV-cache contracts `kv-cache/quantized-append/v1` and
  `attention/sdpa-gqa-quant-kv/v1`, plus scenario KV drift tracking;
- `linear/w8a8-int32-accum-bias/v1` with float32 bias after the scale epilogue;
- MoE `moe/topk-route-combine/v1` with `topk/index-set/v1` comparator and
  Gated DeltaNet `recurrence/gated-deltanet/v1`;
- read-only, numpy-only offline importers for GGUF (`Q8_0`, `Q4_0`, `Q4_1`,
  `Q4_K`, `Q2_K`), AWQ (explicit `pack_order`), GPTQ (explicit `gptq_version`),
  and TorchAO affine INT8/INT4.

0.14 adds MLX affine quantization (`w = q * scale + bias`), and 0.14.3
completes the family across all MLX affine bit widths:

- schemes `mlx-affine-uint2/v1`, `mlx-affine-uint3/v1`, `mlx-affine-uint4/v1`,
  `mlx-affine-uint5/v1`, `mlx-affine-uint6/v1` and `mlx-affine-uint8/v1` with
  storage mapping `uint2` packed for 2-bit, `uint4` packed for 4-bit, and
  `uint8` for 3/5/6/8-bit. All schemes use `per_group` granularity only,
  `group_size` in `{32, 64, 128}` with exact divisibility along the group axis,
  float `bias_value_id`, and `scale`/`bias` dtypes `float32`, `float16` or
  `bfloat16` (uint16 carrier). `zero_point_value_id`, codebook fields and
  `block_shape` must be absent; non-MLX descriptors never emit
  `bias_value_id`. Code ranges are scheme-aware and fail closed for 3/5/6-bit
  (`q > 7`, `q > 31`, `q > 63` rejected in Python and C++);
- twelve built-in contracts `linear/mlx-affine-w{2,3,4,5,6,8}a16/v1` and
  `linear/mlx-affine-w{2,3,4,5,6,8}a16-bf16/v1`, plus capability tokens
  `quantization/mlx-affine/v1` and
  `quantization/mlx-affine-uint{2,3,4,5,6,8}/v1/per_group`;
- Python reference helpers `dequantize_mlx_affine` and
  `mlx_affine_linear_w{2,3,4,5,6,8}a16{,_bf16}` (plus matching
  `linear_mlx_affine_w{2,3,4,5,6,8}a16{,_bf16}_reference` aliases, including
  the 0.14.2 w4/w8 aliases), with bit-exact C++ header parity
  (`QuantizationSpec.has_bias`/`bias_value_id`, `IsMlxAffine`,
  `MlxAffineMaxCode`, `ParseQuantizationSpec`, `DequantizeInputToFloat32`, and
  the `testcase.hpp` MLX dependency branch);
- an offline, numpy-only importer in `inferref.quantization.importers.mlx`
  (`unpack_mlx_uint32_weight`, `import_mlx_affine_weight`,
  `import_mlx_affine_linear_testcase`, and a minimal numpy/stdlib
  `read_safetensors` reader). Lazy exports are also available from
  `inferref.quantization` while core import stays stdlib-only until accessed.
  `unpack_mlx_uint32_weight` accepts `bits in {2, 3, 4, 5, 6, 8}`: power-of-two
  widths use `32 // bits` slots per `uint32` word, while 3/5/6-bit widths decode
  a contiguous little-endian LSB-first bit stream (3 bytes to eight 3-bit
  codes, 5 bytes to eight 5-bit codes, 3 bytes to four 6-bit codes). Large
  weights are unpacked in bounded low-peak chunks. Since 0.14.2
  `scales`/`biases` preserve their native `float32`/`float16`/`bfloat16` wire
  dtype in imported results and saved `v0.4` testcases, and `read_safetensors`
  validates offsets for every standard safetensors dtype while only requiring
  supported dtypes on selected tensors. Layout inference spans
  `{2,3,4,5,6,8} × {32,64,128}`; because 0.14.3 adds 2/3/5/6-bit candidates,
  callers omitting both `bits` and `group_size` may now be ambiguous when two
  pairs share the same `bits * group_size` product: 0.14.3 adds new pairs such
  as 4-bit/32 vs 2-bit/64 and 3-bit/64 vs 6-bit/32 (4-bit/64 vs 8-bit/32 already
  existed in 0.14.0). Ambiguous inference
  fails closed with `QuantizationError`; pass explicit `bits`/`group_size` from
  `config.json` (in-repo callers do). Imported testcases carry a stable
  `mlx-affine-importer[:prefix]` origin and a v0.4 testcase with the matching
  contract.

0.15 adds MLX microscaling quantization and MoE `QuantizedSwitchLinear`:

- **Three microscaling schemes**: `mlx-mxfp4/v1` (FP4 E2M1 codes, OCP E8M0
group-32 scales, `uint4` storage, `uint8` scales), `mlx-mxfp8/v1` (FP8 E4M3
weights, E8M0 group-32 scales, `float8_e4m3fn` storage, `uint8` scales) and
`mlx-nvfp4/v1` (FP4 E2M1 codes, FP8 E4M3 group-16 scales, `uint4` storage,
`float8_e4m3fn` scales, optional scalar `float32` `global_scale_value_id`).
All require `per_group` granularity with exact divisibility, reject
bias/zero-point/codebook/block shape, and fail closed on E8M0 `0xFF`, FP8
E4M3 NaN (`0x7F`/`0xFF`), non-finite `global_scale` or invalid group size.
With nvfp4 `global_scale` the reference uses
`inv = float32(global_scale / (448 * 6))` and `fp4 * (scale * inv)` bit-exactly
against MLX 0.33.0. `global_scale_value_id` is emitted only when set on
`mlx-nvfp4/v1`; existing descriptors remain byte-identical. Microscaling
reuses frozen wire dtypes `uint4` (19), `float8_e4m3fn` (16) and `uint8` (6)
with no wire or version bump;
- **6 linear contracts** `linear/mlx-{mxfp4-w4a16,mxfp8-w8a16,nvfp4-w4a16}{,-bf16}/v1`
with capability `quantization/mlx-microscaling/v1` and per-scheme tokens
`quantization/mlx-{mxfp4,mxfp8,nvfp4}/v1/per_group`, plus
`FP4_E2M1_TABLE`, `decode_e8m0_scale`, `dequantize_mlx_microscaling`, the six
`mlx_{mxfp4,mxfp8,nvfp4}_linear_w{4,8,4}a16{,_bf16}` helpers and matching
`linear_mlx_*_reference` aliases (lazy exports from `inferref.quantization`);
- **18 MoE contracts** `moe/mlx-switch-linear-affine-w{2,3,4,5,6,8}a16{,-bf16}/v1`
and `moe/mlx-switch-linear-{mxfp4-w4a16,mxfp8-w8a16,nvfp4-w4a16}{,-bf16}/v1`
with feature `moe/mlx-switch-linear/v1` (built-in contracts 33 -> 57).
`switch_linear_mlx_reference` dequantizes only active experts in float32,
supports broadcast integer indices, an optional per-expert float32 bias and a
single final `float16`/`bfloat16` rounding;
- **offline importer** `import_mlx_microscaling_weight` and
`import_mlx_microscaling_linear_testcase` for raw NumPy arrays or safetensors
`<prefix>.weight` + `<prefix>.scales` (no `biases` tensor required), writing
`v0.4` testcases with native scale wire dtypes, optional nvfp4 `global_scale`,
stable `mlx-microscaling-importer[:prefix]` origin and distinct value IDs;
- **MLX frontend** support in `compile_mlx_step_trace` for `mxfp4`/`mxfp8`/
`nvfp4` `QuantizedLinear` and affine+microscaling `QuantizedSwitchLinear`
leaves (explicit class name, 3D `[experts, out_features, in_features]`
weights with `axis=2`, every dynamic input preserved with weight last,
optional nvfp4 `global_scale` attribute, no biases for microscaling,
fail-closed guards; `QuantizedEmbedding` remains affine-only);
- **C++ parity** in `quantization.hpp` (exact E8M0 decode including `e == 0`
-> `2**-127`, `FP4_E2M1_TABLE`, nvfp4 `global_scale` arithmetic,
`IsMlxMicroscalingScheme`/`IsMlxMicroscaling()`, `has_global_scale`/
`global_scale_value_id`) and `testcase.hpp` microscaling parameter validation,
with selftest and 6 new deterministic golden cases (110 total).

Known MLX 0.33.0 notes: `nn.QuantizedLinear.__call__` does not forward a
module `global_scale` attribute to `quantized_matmul` (InferRef captures it
and emits the descriptor/parameter; forward parity is verified against direct
`mx.quantized_matmul(..., global_scale=...)`/`mx.dequantize`); CPU
`mx.gather_qmm` rejects `global_scale`, so real-MLX nvfp4 global-scale MoE
parity uses a dequantize + gather/matmul path; there is no upstream
`nn.QuantizedSwitchLinear`, so the frontend recognizes only the explicit
`QuantizedSwitchLinear` class name (checked via duck typing; duck-typed modules
without that class name remain `QuantizedLinear` and 3D weights fail closed); E8M0 byte 254 (`2**127`) can overflow float32 for nonzero
codes and fails closed in InferRef while MLX yields `inf` (E8M0 `0xFF` is
rejected as NaN); built-in MoE contracts take `("x", "indices", "weight")`
with no bias input, while `switch_linear_mlx_reference` accepts an optional
unquantized float32 bias; real MLX `float8_e4m3fn` scales are stored as `U8`
raw bytes in safetensors and selected `F8_E4M3` scale entries fail closed;
`mlx-lm` `QuantizedSwitchLinear(global_scale=True)` uses per-expert shape
`(E,)` and fails closed because `mlx-nvfp4/v1` requires scalar `()` (while
`nn.quantize(..., mode="nvfp4")` on `mlx-lm` MoE sets `global_scale=None` and
is captured); and unquantized `mlx_lm` `SwitchLinear` has no
`bits`/`group_size`/`mode` so it is not recognized as a switch-linear leaf
(pre-existing).

No wire format or format-version bump is required for MLX affine or
microscaling.

Explicit affine INT8 descriptors carry scale/zero-point semantics through
trace extraction, adapter preflight, comparison, Agent, Suite and Alignment.
This is float32 computation with dequantized INT8 weights; hardware integer
accumulation is exposed only through the explicit W8A8 contracts, not
automatically from framework tensors. NF4 uses explicit codebook/block-scale
semantics. In addition to the original flat host importer, a pinned
bitsandbytes 0.50.1 `QuantState` bridge accepts one level of double-quantized
scales and float16/bfloat16/float32 source weights; it expands scales into
ordinary float32 parameters and keeps source output rounding explicit.
Unknown profiles and deeper nesting are rejected. See the
[real-checkpoint audit](https://github.com/Blackwood416/InferRef/blob/main/examples/quantization/README.md#real-bitsandbytes-quantstate-and-double-quantization)
and the
[quantization implementation plan](https://github.com/Blackwood416/InferRef/blob/main/docs/spec/InferRef_Quantization.md).

**0.15.1 scope:** C++ sparse MoE expert-slice dequantization
(`DequantizeExpertSliceToFloat32` for MLX affine and microscaling 3D weights),
additive `frontends.mlx.capabilities` probing in `inferref doctor`,
fail-closed hierarchical `nvfp4` `global_scale` diagnostics, Python 3.11
packaging metadata, Windows CMake install/`find_package`/`add_subdirectory`
consumer CI, evaluation MCP F4/F6/F7/F8 hardening, and consolidation of the
post-0.15.0 Stitch Loop hardening wave (PRs #2–#55). Wire formats are
unchanged from 0.15.0. See the
[0.15.1 release notes](https://github.com/Blackwood416/InferRef/blob/main/docs/releases/0.15.1.md)
and
[0.15.1 specification](https://github.com/Blackwood416/InferRef/blob/main/docs/spec/InferRef_0.15.1_Hardening_and_Release.md).

**0.15.0 scope:** MLX microscaling quantization (`mlx-mxfp4/v1`,
`mlx-mxfp8/v1`, `mlx-nvfp4/v1`) across the Python reference, 6 linear
contracts, C++ header, offline importer and frontend; first-class MoE
`QuantizedSwitchLinear` reference, 18 contracts and frontend capture; and
`compile_mlx_step_trace` microscaling/MoE support. Wire formats are unchanged
from 0.14.3. See the
[0.15.0 release notes](https://github.com/Blackwood416/InferRef/blob/main/docs/releases/0.15.0.md),
[0.15 specification](https://github.com/Blackwood416/InferRef/blob/main/docs/spec/InferRef_0.15_MLX_Microscaling_and_MoE.md),
[contract freeze](https://github.com/Blackwood416/InferRef/blob/main/docs/spec/InferRef_0.15_MLX_Microscaling_and_MoE_Contract.md)
and
[execution plan](https://github.com/Blackwood416/InferRef/blob/main/docs/spec/InferRef_0.15_Execution_Plan.md).

**0.14.x scope:** MLX affine quantization ABI, contracts and C++ parity for
all bit widths `{2,3,4,5,6,8}`; the offline MLX importer; the optional
`inferref[mlx]`/`inferref[mlx-lm]` module/region frontend and
`inferref doctor --frontend` diagnostics; and evaluation MCP parity with 12
tools (3 core + 9 alignment/verify) behind opaque `eval://alignment/*` URIs.
`inferref doctor --frontend mlx --json` now also reports additive
`frontends.mlx.capabilities` (`affine_bits`, `mxfp4`, `mxfp8`, `nvfp4`,
`nvfp4_global_scale_matmul`) without failing when MLX or its backend is absent.
0.14.1 hardened the MLX frontend and packaging (`mlx-lm` platform markers,
effective `granularity="module"` flat traces, subclass re-entrant capture
guard, eager `bfloat16` view evaluation). 0.14.2 hardens real-checkpoint and
engine parity: standard unselected safetensors dtypes, native
`float32`/`float16`/`bfloat16` parameter dtypes, `trace_mlx_lm_step` without
importing `mlx_lm` plus 2D token validation, tied `embed_tokens.as_linear`
capture, fail-closed MoE multi-input/non-2D quantized leaves, chunked weight
unpack, consistent `linear_mlx_affine_*_reference` aliases, and documented
FP32 Mathematical Reference vs MLX Native Execution Reference semantics and
tolerance calibration. 0.14.3 completes MLX affine 2/3/4/5/6/8-bit support:
scheme-aware code ranges, 12 built-in contracts, new reference helpers and
aliases, C++ parity, non-power-of-two bitstream unpacking with an explicit
ambiguity rule for omitted `bits`/`group_size`, and all-bit-width frontend
parity. Wire formats are unchanged from 0.13.2. See the
[0.14.3 release notes](https://github.com/Blackwood416/InferRef/blob/main/docs/releases/0.14.3.md),
[0.14.2 release notes](https://github.com/Blackwood416/InferRef/blob/main/docs/releases/0.14.2.md),
[0.14.1 release notes](https://github.com/Blackwood416/InferRef/blob/main/docs/releases/0.14.1.md)
and the
[0.14.0 release notes](https://github.com/Blackwood416/InferRef/blob/main/docs/releases/0.14.0.md).

The 0.13.x, 0.14.x and 0.15.x packages provide a standalone, numpy-only
quantization reference API (`inferref.quantization`) for affine INT8/INT4/UINT4,
MLX affine uint2/3/4/5/6/8, MLX microscaling mxfp4/mxfp8/nvfp4, NF4, LUT,
scaled FP8, MoE switch-linear, and W8A8 dequantization and float32 Linear
evaluation. Try
`python examples/quantization/int8_reference.py`. For a complete torch-free
trace → testcase → independent engine workflow, including injected-error
debugging, see the [INT8 Linear example](https://github.com/Blackwood416/InferRef/blob/main/examples/quantization/README.md).

### MLX frontend (optional)

The optional `inferref[mlx]` extra adds a module/region-level MLX frontend that
produces a standard `TracePackage` for `inferref alignment`, `inspect` and
`extract`:

```python
from inferref.frontend.mlx import compile_mlx_step_trace, trace_mlx_lm_step

package = compile_mlx_step_trace(
    model,
    inputs,
    output_dir="trace-mlx/",
    step_id="step",
    output_name="output",
)
```

`compile_mlx_step_trace(model, inputs, *, output_dir, step_id=..., output_name=..., granularity="region", include_leaf_quantization=True, layer_pattern=..., model_name=..., seed=None, mx=None)`
records one synthetic `mlx.<kind>.module` operator per leaf module, nested
`WholeModel`/`TransformerBlock`/`Attention`/`MLP`/`Norm`/`Embedding`/`LMHead`/`QuantizedLinear`
regions, restores class-level `__call__`/`as_linear` interception in `finally`,
calls `mx.eval` at captured boundaries, and preserves `bfloat16` as its raw
uint16 carrier. `granularity="region"` (default) keeps the nested region
hierarchy; `granularity="module"` emits `WholeModel` plus flat leaf modules
only, skipping intermediate container spans. `QuantizedLinear` and
`QuantizedEmbedding` leaves automatically attach an MLX affine descriptor for
all six bit widths `{2,3,4,5,6,8}` (mapping to `mlx-affine-uint{bits}/v1` with
`uint2`/`uint4` packed or `uint8` storage), and `QuantizedLinear` also accepts
`mxfp4`, `mxfp8` and `nvfp4` microscaling modes (`mlx-mxfp4/v1`,
`mlx-mxfp8/v1`, `mlx-nvfp4/v1`), failing closed on invalid bit width, group
size, mode or missing attributes. `QuantizedSwitchLinear` leaves capture 3D
`[experts, out_features, in_features]` affine and microscaling weights with
`axis=2`, preserve every dynamic input (`x`, expert `indices`, ...) with the
weight last, and capture an optional nvfp4 `global_scale` module attribute as
a scalar `float32` parameter; microscaling leaves reject non-`None` `biases`
and invalid scale/code bytes. `QuantizedEmbedding` is affine-only. Since
0.14.2 tied embeddings that call `embed_tokens.as_linear(h)` capture the final
projection as a distinct `LMHead`/`QuantizedLinear` leaf reusing the embedding
quantization, and unrecognized multi-input or wrong-rank quantized leaves
fail closed instead of dropping inputs. A quantized trace uses
`format_version` `1.0`; a plain trace uses `0.1`.
`trace_mlx_lm_step(model, prompt_tokens, *, cache=None, output_dir, ...)` is an
`mlx-lm`-compatible prefill/decode helper that wraps the caller-supplied model
without importing `mlx_lm`, so it works on Windows `mlx-cpu` as well as
macOS/Linux. `prompt_tokens` must be 2D `[batch, seq_len]` (array or nested
integer sequence); 1D/empty sequences and non-2D arrays fail closed. The
`mlx-lm` extra remains macOS/Linux only because upstream `mlx_lm` imports the
POSIX-only `resource` module. See
[Reference-mode guidance](https://github.com/Blackwood416/InferRef/blob/main/docs/spec/InferRef_0.14_MLX_Affine_Contract.md#12-reference-mode-guidance-added-0142)
for when to compare against the FP32 Mathematical Reference versus a live MLX
trace and how to calibrate tolerances for fused kernels. Known limitations: the frontend is module/region-level only (no op-level
`mlx.core` tracing); plain non-quantized leaf weights are not interned as
parameter values (only `QuantizedLinear`/`QuantizedEmbedding`/
`QuantizedSwitchLinear` weights/scales/biases and quantized leaf parameters);
MLX 0.33.0 has no upstream `nn.QuantizedSwitchLinear`, so only the explicit
`QuantizedSwitchLinear` class name is recognized (via duck typing; other
duck-typed quantized leaves remain `QuantizedLinear` and 3D weights fail closed); `mlx-lm` `QuantizedSwitchLinear` with
`global_scale=True` exposes per-expert shape `(E,)` and fails closed because
`mlx-nvfp4/v1` requires scalar `()`; unquantized `mlx_lm` `SwitchLinear` is not
recognized as a switch-linear leaf; and MLX 0.33.0 `nn.QuantizedLinear.__call__`
does not forward a module `global_scale` attribute to `quantized_matmul` (the
trace still captures the attribute and emits the descriptor/parameter).

### Trace and compare

```bash
# 1. Produce a reference trace
python examples/mini_llama/run_trace.py --output trace/

# 2. Look at it
inferref inspect trace/ --limit 20
inferref analyze trace/

# 3. Find the semantic regions, then extract a standalone testcase
inferref region detect trace/
inferref testcase extract trace/ --region "RoPE@layers.0.self_attn" -o repro/rope \
    --input-names cos,sin,query,key --output-names q_embed,k_embed

# 4. Run your engine against the testcase, then compare
python examples/engine_sim/rope_numpy.py repro/rope --output engine-out/
inferref compare repro/rope engine-out/ --first-failure
```

For full traces, use `inferref compare reference.trace engine.trace --json`.
Trace pairs use execution-index/output-position alignment and the built-in
`tensor/numeric/v1` comparator. Numeric `--comparison-config` is supported;
explicit scalar tolerance/layout flags override the corresponding config values.
Custom role-based comparator plugins require an extracted testcase.

## Alignment orchestration

InferRef 0.10 adds a persistent alignment workflow for planning validation
boundaries, recording immutable evidence, narrowing the first divergence, and
producing an auditable report; 0.13 adds 2D Step x Layer Alignment Session
v0.2, patch verification, and diagnostic fingerprints:

```bash
inferref align init trace/ engine.adapter.json --dir alignment/
inferref align init trace/ engine.adapter.json --dir alignment-2d/ --scenario scenario/
inferref align plan alignment/
inferref align run alignment/ --limit 1
inferref align status alignment/
inferref align narrow alignment/
inferref align verify-patch alignment/ --rebuild --json
inferref align report alignment/
```

`--scenario` enables temporal + spatial midpoint narrowing with a minimal
testcase plan; `inferref align verify-patch` (and MCP
`inferref_verify_patch`) checks binary freshness, unchanged-binary warnings,
error deltas, and neighbor regressions. Full-mode `compare --first-failure`
output includes deterministic `diagnostic_fingerprints`; `status_only` omits
them.

Alignment sessions keep an event log and distinguish current evidence from
historical or stale results by trace, testcase, adapter, engine revision, and
comparison policy. Every command also supports `--json` for automation. See
[the Alignment Orchestrator specification](https://github.com/Blackwood416/InferRef/blob/main/docs/spec/InferRef_0.10_Alignment_Orchestrator.md),
[the 2D alignment and Adapter v0.3 freeze](https://github.com/Blackwood416/InferRef/blob/main/docs/spec/InferRef_0.13_Alignment_2D_Adapter_v0.3.md)
and [the Agent workflow guide](https://github.com/Blackwood416/InferRef/blob/main/docs/AGENT_WORKFLOW.md).

`region detect` recognises Linear, RMSNorm, RoPE, Attention, SwiGLU and friends from the module
hierarchy and source functions the trace already records — no operator ids, no static export:

```text
Detected 30 semantic region(s), created 30:

    14x  Linear
     5x  RMSNorm
     3x  RoPE
     2x  Attention
     2x  RepeatKV
     2x  SwiGLU
     2x  TransformerBlock
```

Add `--inject-bug` to the engine step to see first-divergence reporting locate the exact element:

```text
First divergence:

  Tensor:    q_embed
  Value id:  47
  Producer:  #40 aten.add.Tensor
  Module:    layers.0.self_attn
  Region:    RoPE@layers.0.self_attn
  Source:    examples/mini_llama/model.py:77 in apply_rotary_pos_emb
  Shape:     [1, 4, 8, 16]
  DType:     float32

Metrics:
  max_abs_error:     2.333312
  max_rel_error:     42.437114
  mean_abs_error:    0.18578845
  rmse:              0.39833667
  cosine_similarity: 0.75503036
  mismatched:        447 / 512

First mismatching element:
  index:     [0, 0, 1, 0]
  reference: -0.52425408
  actual:    0.66629636
```

The producer operator, module path, region and source line are recorded into `testcase.json` at
extraction time, so the report stays actionable even though the engine never saw the model.

## Agent integration

InferRef 0.3 exposes one structured workflow through Python, CLI JSON, and an
optional local MCP stdio server. The CLI can discover its contract and execute a
trusted engine adapter without requiring an Agent to parse human-readable output:

```bash
inferref agent capabilities --json
inferref agent context trace/ --json
inferref agent extract trace/ --region "RoPE@layers.0.self_attn" \
  -o repro/rope --input-names cos,sin,query,key \
  --output-names q_embed,k_embed --json
inferref agent run repro/rope \
  --adapter examples/engine_sim/rope_numpy.alias.adapter.json \
  --runs-dir inferref-runs --json
```

Every response has a versioned envelope with `status`, `data`, `diagnostics`, and
`next_actions`. A numerical mismatch is `fail`; an adapter process or output error
is `error`, so an Agent cannot confuse a kernel bug with a broken test invocation.
Each run receives a unique output directory and writes an `inferref-run.json`
execution record.

The quick start's extracted RoPE region contains internal alias effects. The
ready-to-run `rope_numpy.alias.adapter.json` declares support for those effects.
The minimal `rope_numpy.adapter.json` intentionally omits that declaration for
the capability-preflight demonstration in [the workflow guide](https://github.com/Blackwood416/InferRef/blob/main/docs/AGENT_WORKFLOW.md).
Do not add capabilities to your own adapter unless the engine actually supports them.

InferRef exposes two facades over the same core operations:

```text
Human / exploratory:
  inspect analyze region testcase compare suite scenario

Stable automation / agent facade:
  agent context agent extract agent run agent compare agent run_scenario
```

`inferref agent ...` does not define a separate InferRef execution model. It is
the stable, machine-readable protocol facade over the same core operations.

Install and start the MCP transport with:

```bash
pip install "inferref[agent]"
inferref-mcp --read-root E:/trusted/workspace --write-root E:/trusted/runs
```

From a source checkout, use `pip install -e ".[agent]"` instead.

For a local MCP host, configure the `inferref-mcp` executable from this virtual
environment as a stdio server. The 15 tools are `inferref_capabilities`,
`inferref_context`, `inferref_extract_testcase`, `inferref_compare_outputs`,
`inferref_run_engine`, `inferref_run_scenario`, `inferref_alignment_init`,
`inferref_alignment_plan`, `inferref_alignment_run`,
`inferref_alignment_status`, `inferref_alignment_summary`,
`inferref_alignment_narrow`, `inferref_alignment_note`,
`inferref_alignment_report`, and `inferref_verify_patch`. Read and write roots
are host policy, not tool arguments; requests outside them are rejected. If
omitted, both policies default to the server's current working directory.
These path checks prevent accidental and static lexical/resolve-based escapes;
they are not a strong sandbox boundary against a same-user process racing
directory symlinks or Windows reparse points. The blind evaluation proxy
(`evaluation_mcp.py`) now registers 12 tools: the 3 core tools
(`inferref_capabilities`, `inferref_context`, `inferref_run_engine`) plus the 9
alignment and verification tools (`inferref_alignment_init`,
`inferref_alignment_plan`, `inferref_alignment_run`,
`inferref_alignment_status`, `inferref_alignment_summary`,
`inferref_alignment_narrow`, `inferref_alignment_note`,
`inferref_alignment_report`, `inferref_verify_patch`). Alignment access is
behind opaque `eval://alignment/{trace,adapter,scenario,session}` URIs; an
optional benchmark `alignment` block names `trace`, `adapter`, optional
`scenario` and optional `session_name`. `candidate.required_tools` must contain
the core three and may include any of the 12. Single-testcase benchmarks return
clean structured errors (`alignment_unavailable` / `required_tool_sequence`)
for alignment tools; each `alignment_run` executes one boundary and consumes
one engine run (`limit != 1` returns `invalid_request`), and `verify_patch`
consumes one engine run. Full and `status_only` responses are scrubbed of host
paths and reference payloads, and the audit state machine validates the 12
tools.

Adapter JSON is executable configuration: InferRef uses an argv array and
`shell=False`, but the configured process must still be trusted. The complete
wire contract and threat boundary are in
[InferRef Agent Protocol v0.1](https://github.com/Blackwood416/InferRef/blob/main/docs/spec/InferRef_Agent_Protocol_v0.1.md).

### Use with a coding agent

The [Agent workflow guide](https://github.com/Blackwood416/InferRef/blob/main/docs/AGENT_WORKFLOW.md) is the practical loop for a
coding agent (or an engine developer) asked to validate or fix an engine:
discover the protocol, inspect a trace, extract the smallest testcase, run a
trusted adapter or a stateful scenario, and iterate from the first divergence
to a passing rerun. It is self-contained and assumes nothing beyond a clean
checkout.

The same loop ships as an installable Codex skill in
[`skills/inferref/`](https://github.com/Blackwood416/InferRef/tree/main/skills/inferref/). Install it into the local Codex skill
directory with:

```powershell
Copy-Item -Recurse skills/inferref "$HOME\.codex\skills\inferref"
```

The skill is discovered through the normal Codex skill mechanism and links to
the workflow guide plus the protocol, adapter, and CLI references instead of
duplicating their content. Release builds also attach
`inferref-skill-<version>.tar.gz`; extract it into the skills directory when
working outside a source checkout:

```powershell
tar -xzf inferref-skill-0.15.1.tar.gz -C "$HOME\.codex\skills"
```

### Blind Agent repair evaluation

Evaluation v0.3 runs real coding Agents in independent disposable workspaces
with `inferref_full`, `inferref_status_only` and `no_inferref` arms, optional
repeats and randomized ordering. A
workspace contains only `TASK.md` and the editable `engine.py`; the MCP proxy
uses `eval://` URIs and keeps reference arrays inside the host evaluator. The
candidate engine receives input-only `.irtensor` files. After the Agent exits,
the host silently reruns the final `engine.py` against the visible case and three
holdouts, so a historical PASS from an earlier patch cannot be combined with a
different final patch.

The Codex driver uses `--ignore-user-config` so user plugins and unrelated MCP
servers cannot enter the evaluation session. A local gateway therefore has to be
passed explicitly at run time with `--codex-config <json>` (a JSON object of
Codex `-c` overrides) and `--codex-model <model>`; values are passed without a
shell, and only the override keys, not their values, enter the public argv policy.
The audit file is atomically checkpointed with a valid terminal footer after
every tool call, because some Agent CLIs terminate MCP children without a graceful
stdio shutdown. Its validator also enforces the evaluation tool/operation/status
state machine and exact engine-run counter transitions. The footer detects
corruption and torn writes; it is not authentication against a same-user process
that can rewrite the complete stream.

Here, “blind” means candidate-input blind, oracle-isolated, and hidden from the
Agent workspace. It does not mean adversarially secret: holdout metadata is in the
public benchmark, the processes share one OS user, and hashes detect final-state
changes rather than reads or modify-then-restore behavior.

The manual dual-Agent gate uses fresh Codex and Claude sessions and requires both
to pass within four engine runs. The original M4 suite has three deterministic
benchmarks (`rope_sign`, `nf4_block_scale_offset`, `kv_cache_index_stride`),
and 0.13 adds three harder Python benchmarks (`quant_kv_decode_drift`,
`moe_topk_dispatch_stride`, `deep_layer_2d_narrow`) plus the native C++
`cpp_lut_q2_kernel` benchmark driven through adapter v0.3 and alignment.

```bash
inferref agent evaluate examples/agent_eval/rope_sign/benchmark.json \
  --agents codex,claude \
  --report-dir .scratch/agent-eval/rope-sign \
  --public-attestation .scratch/attestations/rope-sign.json \
  --json
```

For the controlled ablation, add `--diagnostic-mode status_only`. The MCP tools
then return PASS/FAIL and artifact names without tensor metrics, first-failure
coordinates, shapes, or execution logs; the sealed audit and attestation binding
are unchanged. The default `full` mode retains the diagnostic payloads.

```bash
inferref agent evaluate examples/agent_eval/nf4_block_scale_offset/benchmark.json \
  --agents codex,claude \
  --report-dir .scratch/agent-eval/nf4-status-only \
  --diagnostic-mode status_only \
  --json
```

For an isolated local gateway, the same command adds Codex and Claude overrides:

```bash
inferref agent evaluate examples/agent_eval/nf4_block_scale_offset/benchmark.json \
  --agents codex,claude \
  --report-dir .scratch/agent-eval/nf4-local \
  --codex-config /path/to/codex-gateway.json \
  --codex-model provider/model \
  --claude-settings /path/to/claude-settings.json \
  --claude-model provider/model \
  --json
```

When Claude Code must use a local provider configuration, pass it only at run
time with `--claude-settings /path/to/settings.json`. A custom provider can also
select its concrete model with `--claude-model MODEL`; Codex uses
`--codex-config` plus `--codex-model`. The evaluator records model
identity as `requested_only` or `cli_self_reported`, including the evidence source
and whether a reported value matches the request. This is not provider-signed
model identity. The settings path and contents are never copied into the report
or benchmark manifest.

The private report contains bounded CLI output. A formal public attestation can
only be emitted by a fresh `python -I` worker; ordinary Python API runs and
injected drivers produce explicitly labelled development evidence. The worker
resolves each Agent command once, uses that exact command for `--version` and
execution, and hashes every executable component before version detection, after
version detection, and after the Agent exits. On Windows this binds `node.exe` and
`codex.js` separately for Codex, and the actual Claude executable for Claude.

Attestation v0.6 binds repository, runtime, distribution, evaluator source and
benchmark evidence before and after evaluation, plus the Agent command-chain
hashes, a path-free normalized argv policy with a verifiable digest, model
evidence level and request-satisfaction verdict, sealed MCP audit, final patch,
visible/holdout results, transcript hashes, duration, available usage/cost, and
per-cell aggregates; Attestation v0.5 remains readable.
When Claude Code uses `--claude-settings`, the settings file is captured
no-follow before and after the Agent run; the attestation publishes only size,
SHA-256 and an unchanged verdict, never the path or contents. A CLI that
self-reports a model different from the requested one fails the benchmark as an
`identity_policy_failure` and is refused by formal attestation.

The isolated worker's launch evidence is a canonical policy object (`-I -m`,
request transport, request byte SHA-256, Python executable hash) with a
recomputable `launch_policy_sha256`; the parent cross-checks the request hash
against the worker report. Agent argv is split into an instance digest and the
public path-free policy digest so third parties can verify the policy without
private paths or prompts.

It excludes reasoning, credentials, reference payloads, executable absolute
paths, and local settings paths. Full model event streams remain untracked.
Ordinary CI uses a deterministic fake Agent to test this evaluator and produces
development evidence; it does not spend model tokens or claim autonomous repair.
The machine-readable contracts are
[`rope_sign`](https://github.com/Blackwood416/InferRef/blob/main/examples/agent_eval/rope_sign/benchmark.json),
[`nf4_block_scale_offset`](https://github.com/Blackwood416/InferRef/blob/main/examples/agent_eval/nf4_block_scale_offset/benchmark.json),
[`kv_cache_index_stride`](https://github.com/Blackwood416/InferRef/blob/main/examples/agent_eval/kv_cache_index_stride/benchmark.json),
[`quant_kv_decode_drift`](https://github.com/Blackwood416/InferRef/blob/main/examples/agent_eval/quant_kv_decode_drift/benchmark.json),
[`moe_topk_dispatch_stride`](https://github.com/Blackwood416/InferRef/blob/main/examples/agent_eval/moe_topk_dispatch_stride/benchmark.json),
[`deep_layer_2d_narrow`](https://github.com/Blackwood416/InferRef/blob/main/examples/agent_eval/deep_layer_2d_narrow/benchmark.json),
and the C++
[`cpp_lut_q2_kernel`](https://github.com/Blackwood416/InferRef/blob/main/examples/agent_eval/cpp_lut_q2_kernel/benchmark.json)
manifest (driven by `adapter.json` v0.3 and `prepare.py`).

The M4 `status_only` mode enables a controlled full-diagnostics vs PASS/FAIL-only
ablation with identical holdouts. It does not by itself establish that InferRef
diagnostics improve an Agent over ordinary tests; that still requires real
model runs and a no-InferRef arm.

## Semantic analysis

Semantic labels are annotation over an authoritative physical trace, never a replacement for it
(SPEC §17). Detection is therefore explicit — either after the fact:

```bash
inferref region detect trace/ --dry-run          # see what it would create
inferref region detect trace/ --min-confidence 1.0   # only certain matches
inferref region detect trace/ --detector source_function
```

or during tracing:

```bash
inferref trace run_model.py -o trace/ --semantic-analysis
```

Three detectors ship today, scored per IR §32:

| Detector | Evidence | Confidence |
| --- | --- | --- |
| `module_type` | `torch.nn.Linear` and other built-ins | 1.00 — deterministic |
| `module_type` | class names like `Qwen3RMSNorm`, `LlamaAttention` | 0.90 — very strong |
| `source_function` | `apply_rotary_pos_emb`, `repeat_kv`, … | 0.95 — very strong |
| `cache_update` | cache source frame plus storage mutation | 0.95 — very strong |
| `cache_update` | cache source frame plus tensor concatenation | 0.90 — strong |

Regions nest and may overlap (IR §36): a `Linear@layers.0.self_attn.q_proj` sits inside
`Attention@layers.0.self_attn` inside `TransformerBlock@layers.0`. `inspect` shows the chain
innermost-first, and reports pick the most specific one:

```text
    #37 aten.neg.default(t43 [1,4,8,8] float32)
        at examples/mini_llama/model.py:68 in rotate_half
        semantic: RoPE(0.95) < Attention(0.90) < TransformerBlock(0.90)
```

Matching uses the whole source stack, so operators from an inlined helper land in their caller's
region — `rotate_half`'s slice/neg/cat operators belong to RoPE, which is what makes the detected
region a clean contiguous slice rather than one with holes.

### KV-cache mutation path

The static-cache example performs a three-token prefill followed by one decode
step, then checks both calls against uncached causal attention:

```bash
python examples/mini_llama/run_kv_cache_trace.py --output trace-kv/
inferref inspect trace-kv/ --operator aten.copy_.default
inferref region list trace-kv/
inferref testcase extract trace-kv/ --region "KVCacheUpdate@cache#1" -o repro/cache-decode
```

The two cache storages remain allocated while their immutable Trace Values
advance from version 0 to 1 (prefill) and 1 to 2 (decode). Semantic analysis
splits the repeated cache-module invocation into `KVCacheUpdate@cache#0` and
`KVCacheUpdate@cache#1`; both mutation regions produce standalone testcase
payloads without filename collisions between storage generations.

The real-model suite also runs Hugging Face's `LlamaForCausalLM` with both
`DynamicCache` and `StaticCache`, entirely from a tiny random config (no model
download). For `StaticCache`, each decoder layer records three writes per phase:
the cumulative length plus key/value `index_copy_` operations. The
`cache_update` detector uses the cache source frame together with those
physical effects, so it can safely recognise the generic HF method named
`update` without matching every `update()` in the program. It requires at least
two mutation/concatenation signals, consistent with key and value handling.
Extracted prefill and decode regions are replayed independently with NumPy and
compared exactly to their `.irtensor` references.

## Comparison plugins

Numerical comparison is extensible. `inferref comparator list/show` inspects
the built-in and plugin registry; `--comparator` and `--comparison-config`
select a plugin and its configuration on `compare`, `agent
compare/run/run_scenario`, `scenario run`, and `suite run`. The default is
`tensor/numeric/v1`. Third-party comparators register through the
`inferref.comparators` entry-point group and are verified by `inferref doctor
--verify-plugins`; see [EXTENDING](https://github.com/Blackwood416/InferRef/blob/main/docs/EXTENDING.md).

## Tracing your own model

```python
import inferref

with torch.no_grad(), inferref.trace(output="trace/", scope="model.layers.0",
                                     capture_tensors="all") as session:
    session.mark_input("input_ids", input_ids)
    session.mark_output("logits", model(input_ids).logits)
```

Or trace a script you do not control — module paths and `--scope` filtering come from PyTorch's
global module hooks, so the script needs no changes:

```bash
inferref trace run_model.py --scope model.layers.0 -o trace/ -- --batch 4
```

## CLI

| Command | Purpose |
| --- | --- |
| `inferref doctor` | Diagnose the installation and accelerator state |
| `inferref trace` | Run a script under tracing (SPEC §33) |
| `inferref inspect` | Operators, tensors, module paths, source locations (SPEC §34) |
| `inferref analyze` | Operator/region/payload coverage and signature counts (SPEC §25) |
| `inferref validate` | Check all ten Trace IR invariants (IR §48) |
| `inferref compare` | Testcase-vs-engine or trace-vs-trace, `--first-failure` (SPEC §35) |
| `inferref testcase extract` | Standalone operator or region testcase (SPEC §23) |
| `inferref testcase dedup` | Group executions into unique signatures (SPEC §24) |
| `inferref region detect` | Find semantic regions automatically (SPEC §17) |
| `inferref region create/list/delete` | Reference regions (SPEC §37) |
| `inferref region recommend` | Score and rank regions for engine extraction |
| `inferref contract list/show/validate` | Built-in and plugin executable contracts (Contract Schema v0.1) |
| `inferref comparator list/show` | Inspect built-in and plugin comparison plugins |
| `inferref adapter scaffold` | Generate a compilable adapter or runtime-bridge project from a testcase |
| `inferref agent capabilities/context` | Versioned discovery and artifact context |
| `inferref agent extract/compare/run` | Structured Agent and engine-adapter loop |
| `inferref agent run_scenario` | Execute a stateful testcase chain through one adapter |
| `inferref agent evaluate` | Run the blind repair benchmark with external coding Agents |
| `inferref scenario validate/run` | Ordered testcase chains with state binding (Scenario v0.1) |
| `inferref suite validate/run/report` | Validate and run testcase suites, render matrix reports |
| `inferref align init/plan/run/status/summary/narrow/note/verify-patch/report` | Alignment Orchestrator: evidence-driven engine alignment |
| `inferref alignment` | Alias for `inferref align` |
| `inferref export` | Whole trace as one JSON document |

Every command accepts `--json` for agent and CI consumption (SPEC §42), except
`export`, which always emits JSON. `compare` exits non-zero on failure while
still emitting a full JSON report.

## Engine side (no PyTorch, no Python)

A prebuilt `inferref-cpp-<version>.tar.gz` is attached to each
[GitHub Release](https://github.com/Blackwood416/InferRef/releases). The source
tree also contains the header-only, dependency-free `cpp/include/inferref/` —
copy it into your engine tree, or build the bundled tools:

```bash
# Windows (from a shell with the VS environment initialised)
cmake -S cpp -B cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DINFERREF_CPP_WERROR=ON
cmake --build cpp/build

cpp/build/inferref_selftest            # binary-format self-test
cpp/build/inferref_compare ref.irtensor actual.irtensor
```

`inferref_compare` produces the same metrics as the Python comparator and returns 0 on PASS,
1 on FAIL, so it drops straight into a CI step.

`cpp/CMakeLists.txt` exposes five CMake options:

| Option | Default | Purpose |
| --- | --- | --- |
| `INFERREF_CPP_WERROR` | `OFF` | Treat C++ compiler warnings as errors (`/WX` / `-Werror`). |
| `INFERREF_BUILD_EXAMPLES` | `ON` when top-level (`OFF` via `add_subdirectory`) | Build C++ example executables (`inferref_compare`, `inferref_bridge`). |
| `INFERREF_BUILD_TESTS` | `ON` when top-level (`OFF` via `add_subdirectory`) | Build and register C++ self-tests with CTest. |
| `INFERREF_INSTALL` | `ON` when top-level (`OFF` via `add_subdirectory`) | Install C++ headers and CMake package config files. |
| `INFERREF_BUILD_SYCL` | `OFF` | Build the native Intel XPU testcase engine (`inferref_sycl_engine`, requires IntelLLVM). |

## Layout

| Path | Depends on | Purpose |
| --- | --- | --- |
| `inferref/ir/` | stdlib | Trace IR v0.1 records, package I/O, validation |
| `inferref/tensor/` | numpy | `.irtensor` binary codec |
| `inferref/compare/` | numpy | Metrics, tolerance policy, layout diffing, reports |
| `inferref/testcase/` | numpy | Testcase projection & signature dedup |
| `inferref/contracts/` | stdlib | Executable contract registry, schema, relations |
| `inferref/comparison/` | numpy | Comparison Spec v0.1 resolution, per-field sources |
| `inferref/comparators/` | numpy | Comparator plugin registry and numeric comparator |
| `inferref/region/` | stdlib | Region boundary derivation (IR §34) |
| `inferref/semantic/` | stdlib | Semantic detectors (SPEC §17, §56) |
| `inferref/inspect/` | stdlib | Text views and coverage analysis |
| `inferref/agent/` | numpy + optional MCP | Agent envelope, engine adapter, MCP transport |
| `inferref/alignment/` | numpy | Alignment Orchestrator sessions, boundaries, narrowing, reports |
| `inferref/quantization/` | numpy | Quantization specs, reference dequant/linear kernels, format importers |
| `inferref/suite/` | numpy | Suite manifests, matrix runs, HTML/JSON reports |
| `inferref/scenario/` | numpy | Scenario schema, validation, stateful replay |
| `inferref/adapter/` | stdlib | Adapter scaffold generator |
| `inferref/cli/` | numpy | argparse CLI; imports torch only for `trace` |
| `inferref/frontend/pytorch/` | torch | Dispatcher-level runtime tracer |
| `inferref/frontend/mlx/` | optional `mlx` | Module/region-level MLX tracer |
| `cpp/include/inferref/` | — | Header-only C++ reader + comparator |

## Notes on the tracing implementation

Findings that shaped the frontend and constrain how it may be modified:

- **`Tensor._version` cannot detect mutation from inside `__torch_dispatch__`.** The version
  counter is bumped by the autograd layer, which sits *above* the dispatch mode, so it reads
  identically before and after the operator runs. Writes are instead derived from the operator
  schema and InferRef maintains its own storage versions (IR §15).
- **Schema writes must be bound by name as well as position.** `aten.add.out` declares its write
  on a `kwarg_only` argument, and `aten._foreach_add_` declares one on a `List[Tensor]`; binding
  by position into `args` alone loses both. Aliased writes are collected into an ordered set so a
  storage advances exactly one generation per operator.
- **`data_ptr` is recycled after a storage is freed.** The storage table is guarded with
  `StorageWeakRef` so two unrelated allocations never alias onto one `storage_id` (IR §14).
- **Tensor capture re-enters the dispatch mode.** `.contiguous()`/`.view()`/`.cpu()` are
  themselves ATen ops, so capture runs under a re-entrancy guard; `mark_input`/`mark_output`
  use the same guard since they touch tensors outside `__torch_dispatch__`.
- **Value identity and payload identity are separate.** A trace value is keyed on
  `runtime_object_id` as well as storage/version/layout, so the graph records what actually ran —
  without it, `y = x.detach()` would steal `x`'s identity from later consumers and fabricate a
  serial dependency. Payloads are keyed on content and layout only, so two distinct values still
  share one `.irtensor` (IR §39).

Payloads are written in canonical logical contiguous order (IR §20). A tensor's recorded `stride`
describes the *reference* tensor's layout for debugging (SPEC §29) and does not describe the
payload — which is why a stride difference is reported but is not a failure by default (SPEC §20).
Pass `--strict-layout` to enforce it.

## Tests

```bash
python -m pytest tests -q
python -m pytest tests/core -q                          # no PyTorch required
python -m pytest tests/docs -q                          # docs, skill, and repo hygiene
python -m pytest tests/core -m "slow and not cpp" -q    # slow core acceptance tests
python -m pytest tests/core -m cpp -q                   # C++ pytest integration suites
python -m pytest tests/core tests/agent/test_cpp_lut_benchmark.py -m cpp -q  # full CI C++ selection
ruff check inferref tests scripts .circleci examples corpus  # pinned in .[dev]
mypy inferref scripts .circleci corpus                       # pinned in .[dev]
mypy --explicit-package-bases --namespace-packages examples  # pinned in .[dev]
mypy --platform win32 inferref scripts .circleci corpus      # pinned in .[dev]
mypy --platform win32 --explicit-package-bases --namespace-packages examples  # pinned in .[dev]
python .circleci/check_ci.py mypy-ratchet --max-suppressed 0
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DINFERREF_CPP_WERROR=ON
cmake --build cpp/build --config Release
ctest --test-dir cpp/build --output-on-failure -C Release
```

The default suite (`-m "not slow and not cpp and not benchmark"`) is hermetic — no downloads, no
network, and no C++ compiler required — and split along the dependency boundary (the opt-in
`@pytest.mark.slow` `pip` build-isolation test in `tests/core/test_contract_registry.py` may invoke
`pip` to provision its build backend; opt-in `@pytest.mark.cpp` integration tests run with `-m cpp`,
and `@pytest.mark.benchmark` timing microbenchmarks run with `-m benchmark`); static checks use the
`ruff` and `mypy` versions pinned in `.[dev]`:

| Suite | Requires torch | Covers |
| --- | --- | --- |
| `tests/core` | No | Trace IR, `.irtensor` codec, comparator, validation, semantic detection |
| `tests/agent` | No (optional `mcp`) | MCP server, alignment MCP tools, ablation, blind repair evaluation |
| `tests/docs` | No | Workflow guide, Codex skill, README, and repository hygiene checks |
| `tests/frontend` | Yes | Tracing semantics, testcases, regions, CLI, end-to-end |
| `tests/mlx` | Optional `mlx` | MLX frontend integration (`@pytest.mark.mlx`, skips cleanly) |
| `ctest --test-dir cpp/build` | No | Header-only C++ `.irtensor` reader, comparator, and self-test |

`tests/core` is verified to run with `import torch` hard-blocked, which is how Trace IR §57
criterion 10 is enforced rather than assumed. All ten acceptance criteria are covered.

The core/frontend CPU matrix runs on CircleCI — core with no torch installed at all, the
frontend against torch 2.1 (the verified floor) and current, one leg against real `transformers`
model code, and the C++ reader on Linux and Windows — see
[.circleci/config.yml](https://github.com/Blackwood416/InferRef/blob/main/.circleci/config.yml). GitHub Actions hosts the GPU, XPU, and nightly
gates in [.github/workflows/](https://github.com/Blackwood416/InferRef/tree/main/.github/workflows/).

## License

Apache-2.0
