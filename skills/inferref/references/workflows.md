# Workflows

## 1. Validate an existing adapter against one testcase

```powershell
inferref agent context cases/rope --json
inferref agent run cases/rope --adapter examples/engine_sim/rope_numpy.adapter.json --runs-dir runs --json
```

Interpret the envelope:

- `pass` - the adapter agrees with the reference; move on.
- `fail` - read `data.comparison.first_failure`, fix the engine, rerun.
- `error` - read `data.execution` (stderr, exit code, command, cwd) and
  `data.adapter`.

To compare an output directory that already exists, skip the run:

```powershell
inferref agent compare cases/rope engine-out/ --json
```

## 2. Extract a failing region from a trace and isolate it

Record a trace with semantic analysis (pass `--capture-tensors all` so boundary
payloads are saved and `-- --no-trace` so `examples/mini_llama/run_trace.py`
does not open a nested `inferref.trace(...)` session):

```powershell
inferref trace examples/mini_llama/run_trace.py -o trace/ --capture-tensors all --semantic-analysis --json -- --no-trace
```

Find the region that contains the failing kernel:

```powershell
inferref analyze trace/ --json
inferref inspect trace/ --json
inferref region detect trace/ --dry-run --json
inferref region detect trace/ --json
```

Project the region into a standalone testcase (replace `<region>` with a
detected name, pass `--input-names` in first-use order `cos,sin,query,key`
matching `examples/mini_llama/model.py`, and pass `--contract` when the
operation has one):

```powershell
inferref agent extract trace/ --region <region> -o cases/<region> --input-names cos,sin,query,key --output-names q_embed,k_embed --contract rope/rotate-half/v1 --json
```

Isolate the failure against the numpy reference engine (use the alias-capable
adapter because the extracted RoPE region uses view/slice ops that derive
`alias_effects`):

```powershell
inferref agent run cases/<region> --adapter examples/engine_sim/rope_numpy.alias.adapter.json --runs-dir runs --json
```

If an earlier trace was recorded without tensor payloads and the extracted
testcase is not reproducible, re-trace with `--capture-tensors all` (or
`--capture-tensors full`) and re-extract.

## 3. Run a KV scenario: reference state, then engine state

Validate the committed fixture first:

```powershell
inferref scenario validate tests/fixtures/scenarios/kv-chain --json
```

Run with reference state (default) - each step receives reference state, so a
failure is localised to one kernel:

```powershell
inferref agent run_scenario tests/fixtures/scenarios/kv-chain --adapter <kv-adapter.json> --runs-dir runs --state-mode reference --json
```

Run with engine state and numeric state comparison - engine state feeds the next
step, and a corrupted cache write is reported at the producing step
(`state_status` becomes `state_mismatch` or `state_shape_mismatch` /
`state_dtype_mismatch` and the chain stops):

```powershell
inferref agent run_scenario tests/fixtures/scenarios/kv-chain --adapter <kv-adapter.json> --runs-dir runs --state-mode engine --compare-state --json
```

The adapter must declare capabilities covering every step's derived
requirements (the fixture steps are float32, rank <= 4, with
`multiple_outputs` on the prefill step). Read `data.steps[].state_status` and
`data.steps[].run` to localise the first divergence.

## 4. 2D Step x Layer stateful decode narrowing

For a stateful decode engine with step and layer boundaries, initialize a
scenario-backed Alignment Session v0.2 and use temporal + spatial midpoint
narrowing instead of guessing:

```powershell
inferref align init trace/ adapter.json --dir alignment/ --scenario scenario/ --json
inferref align plan alignment/ --json
inferref align run alignment/ --boundary step:0 --json
inferref align narrow alignment/ --json
```

`align narrow` returns the smallest confirmed failing boundary, temporal/spatial
midpoint probes, and a minimal testcase plan for the isolated step/region.
Record any custom tooling escape hatch with
`inferref align note alignment/ <boundary> missing-observation "<reason>" --json`.

## 5. C++ compiled-engine patch loop (Adapter v0.3 + verify_patch)

Use an Engine Adapter v0.3 with `binary_paths` and an opt-in `build` hook so
binary freshness is fingerprinted automatically:

```powershell
inferref align init trace/ adapter.json --dir alignment/ --json
inferref align run alignment/ --boundary region:1 --json
# edit engine.cpp, then rebuild and re-verify the failing boundary + neighbors
inferref align verify-patch alignment/ --rebuild --json
```

`inferref align verify-patch` delegates to `inferref_verify_patch` and reports
`binary_changed`, an unchanged-binary warning when appropriate, error delta,
first-failure movement, and neighbor regressions. Omit `--rebuild` to check
whether the built binary actually changed; pass `--no-neighbors` for the active
boundary only.

In full-mode compare output, inspect `diagnostic_fingerprints` (for example
`sign_inversion`, `group_boundary_periodic`, `single_slice_localized`) to guide
the fix; they are omitted in `status_only` evaluation responses.

## 6. MLX quantization import (affine + microscaling), MoE, and MLX frontend trace

MLX affine schemes are `mlx-affine-uint2/v1`, `mlx-affine-uint3/v1`,
`mlx-affine-uint4/v1`, `mlx-affine-uint5/v1`, `mlx-affine-uint6/v1` and
`mlx-affine-uint8/v1` (`w = q * scale + bias`; storage `uint2` packed for
2-bit, `uint4` packed for 4-bit, `uint8` for 3/5/6/8-bit; `per_group` only;
`group_size` 32/64/128 with exact divisibility; float `bias_value_id`;
`scale`/`bias` dtypes float32/float16/bfloat16; scheme-aware code ranges fail
closed for 3/5/6-bit, rejecting `q > 7/31/63`). The twelve built-in contracts
are `linear/mlx-affine-w{2,3,4,5,6,8}a16/v1` and
`linear/mlx-affine-w{2,3,4,5,6,8}a16-bf16/v1`, with capability tokens
`quantization/mlx-affine/v1` and
`quantization/mlx-affine-uint{2,3,4,5,6,8}/v1/per_group`.

MLX microscaling schemes are `mlx-mxfp4/v1` (FP4 E2M1 codes with OCP E8M0
group-32 scales; `uint4` storage, `uint8` scales), `mlx-mxfp8/v1` (FP8 E4M3
weights with E8M0 group-32 scales; `float8_e4m3fn` storage, `uint8` scales) and
`mlx-nvfp4/v1` (FP4 E2M1 codes with FP8 E4M3 group-16 scales; `uint4` storage,
`float8_e4m3fn` scales, optional scalar `float32` `global_scale_value_id`).
All three require `per_group` granularity, exact divisibility, no
bias/zero-point/codebook/block shape, and fail closed on E8M0 `0xFF`, FP8 E4M3
NaN (`0x7F`/`0xFF`), non-finite `global_scale`, invalid group sizes or unknown
schemes. With nvfp4 `global_scale` the reference computes
`inv = float32(global_scale / (448 * 6))` and `fp4 * (scale * inv)`
bit-exactly against MLX 0.33.0. The six built-in linear contracts are
`linear/mlx-mxfp4-w4a16/v1`, `linear/mlx-mxfp4-w4a16-bf16/v1`,
`linear/mlx-mxfp8-w8a16/v1`, `linear/mlx-mxfp8-w8a16-bf16/v1`,
`linear/mlx-nvfp4-w4a16/v1` and `linear/mlx-nvfp4-w4a16-bf16/v1` with
capability `quantization/mlx-microscaling/v1` and per-scheme tokens
`quantization/mlx-mxfp4/v1/per_group`, `quantization/mlx-mxfp8/v1/per_group`
and `quantization/mlx-nvfp4/v1/per_group`. Reference helpers are
`FP4_E2M1_TABLE`, `decode_e8m0_scale`, `dequantize_mlx_microscaling`, the six
`mlx_{mxfp4,mxfp8,nvfp4}_linear_w{4,8,4}a16{,_bf16}` helpers and matching
`linear_mlx_*_reference` aliases (lazy exports from `inferref.quantization`).

MoE `QuantizedSwitchLinear` adds 18 contracts: the 12 affine
`moe/mlx-switch-linear-affine-w{2,3,4,5,6,8}a16{,-bf16}/v1` and 6 microscaling
`moe/mlx-switch-linear-{mxfp4-w4a16,mxfp8-w8a16,nvfp4-w4a16}{,-bf16}/v1`, with
inputs `("x", "indices", "weight")`, no bias input, and feature
`moe/mlx-switch-linear/v1`. `switch_linear_mlx_reference` dequantizes only
active experts, supports broadcast `int32`/`uint32`/`int64` indices, an
optional per-expert `float32` bias and one final `float16`/`bfloat16`
rounding. Built-in contracts total 57.

Check the MLX backend before tracing:

```powershell
inferref doctor --frontend mlx --json
inferref doctor --device metal --json
```

Import an MLX affine layer offline and write a standalone v0.4 testcase.
Supported bit widths are `{2, 3, 4, 5, 6, 8}`; non-power-of-two widths unpack
a contiguous little-endian LSB-first bit stream in bounded chunks. Pass
explicit `bits`/`group_size` from `config.json` when the packed weight and
scales shapes are ambiguous: ambiguity occurs when two candidate pairs share
the same `bits * group_size` product (0.14.3 adds pairs such as 4-bit/32 vs
2-bit/64 and 3-bit/64 vs 6-bit/32; 4-bit/64 vs 8-bit/32 already existed in
0.14.0), and ambiguous inference fails closed with `QuantizationError`.

```python
from inferref.quantization.importers.mlx import (
    import_mlx_affine_linear_testcase,
    import_mlx_affine_weight,
    read_safetensors,
    unpack_mlx_uint32_weight,
)

result = import_mlx_affine_linear_testcase(
    x,
    "model.safetensors",
    layer_prefix="model.layers.0.self_attn.q_proj",
    bits=4,
    group_size=64,
    x_dtype="float16",
    output_dir="cases/mlx-q_proj",
)
```

The imported testcase carries a stable `mlx-affine-importer[:prefix]` origin
and binds the matching `linear/mlx-affine-*` contract. Imported results and the
saved v0.4 quantization parameters preserve native `float32`/`float16`/
`bfloat16` scale/bias wire dtypes; `read_safetensors` validates offsets for all
standard safetensors dtypes while only requiring supported dtypes on selected
tensors; `unpack_mlx_uint32_weight` unpacks large weights in bounded chunks.
The same functions are lazily exported from `inferref.quantization`, together
with all twelve helpers `mlx_affine_linear_w{2,3,4,5,6,8}a16{,_bf16}` and the
matching `linear_mlx_affine_w{2,3,4,5,6,8}a16{,_bf16}_reference` aliases.

Import an MLX microscaling layer offline. `mode` is required (`mxfp4`,
`mxfp8` or `nvfp4`); pass raw NumPy `(weight, scales)` arrays or a safetensors
path plus `layer_prefix` selecting `<prefix>.weight` and `<prefix>.scales`
(no `biases` tensor is read):

```python
from inferref.quantization.importers.mlx import (
    import_mlx_microscaling_linear_testcase,
    import_mlx_microscaling_weight,
)

imported = import_mlx_microscaling_weight(
    packed_weight, scales, mode="nvfp4", scale_value_id=1,
    global_scale=global_scale, global_scale_value_id=2,
)
case = import_mlx_microscaling_linear_testcase(
    x,
    "model.safetensors",
    layer_prefix="model.layers.0.self_attn.q_proj",
    mode="mxfp4",
    x_dtype="float16",
    output_dir="cases/mlx-mxfp4-q_proj",
)
```

The saved v0.4 testcase preserves native scale wire dtypes (`uint8` for
mxfp4/mxfp8, `float8_e4m3fn` for nvfp4), writes an optional nvfp4
`global_scale` as a scalar `float32` parameter, allocates distinct value IDs,
and uses the stable origin `mlx-microscaling-importer[:prefix]`. E8M0 `0xFF`,
FP8 E4M3 NaN bytes, invalid group sizes, non-finite `global_scale` and
`global_scale` on mxfp4/mxfp8 fail closed. Real MLX `float8_e4m3fn` scales are
stored as `U8` raw bytes in safetensors; selected `F8_E4M3` scale entries fail
closed per frozen D5. Both functions are lazily exported from
`inferref.quantization` and `inferref.quantization.importers`.

Trace an MLX model at module/region level (no op-level `mlx.core`
interception; synthetic `mlx.<kind>.module` operators; `bfloat16` preserved as
raw uint16; `QuantizedLinear`/`QuantizedEmbedding` auto-attach MLX affine
descriptors for all six bit widths `{2,3,4,5,6,8}` with `uint2`/`uint4` packed
or `uint8` storage, and `QuantizedLinear` also accepts `mxfp4`/`mxfp8`/`nvfp4`
microscaling modes; `QuantizedEmbedding` remains affine-only; quantized trace
`format_version` `1.0`, plain `0.1`):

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

Tied embeddings that call `embed_tokens.as_linear(h)` capture the final
projection as a distinct `LMHead`/`QuantizedLinear` leaf and
`<embed_path>.as_linear` region span that reuses the embedding quantization.
`QuantizedSwitchLinear` leaves (explicit `QuantizedSwitchLinear` class name;
other duck-typed quantized leaves must be rank-2 `QuantizedLinear`, so 3D
duck-typed leaves fail closed) capture 3D `[experts, out_features, in_features]` affine and microscaling
weights with `axis=2`, preserve every dynamic input (`x`, expert `indices`,
...) with the weight last, and capture an optional nvfp4 `global_scale`
attribute as a scalar `float32` parameter. Microscaling leaves reject
non-`None` `biases`, wrong bits/group sizes or ranks, E8M0 `0xFF`, FP8 E4M3
NaN bytes and non-finite/non-scalar `global_scale`; unrecognized multi-input
or wrong-rank quantized leaves fail closed with `HierarchicalTraceError`
instead of dropping inputs.

Known MLX 0.33.0 limitations: `nn.QuantizedLinear.__call__` does not forward a
module `global_scale` attribute to `quantized_matmul` (InferRef captures the
attribute and emits the descriptor/parameter; forward parity is verified
against direct `mx.quantized_matmul(..., global_scale=...)`/`mx.dequantize`);
CPU `mx.gather_qmm` rejects `global_scale`, so nvfp4 global-scale MoE parity
uses a dequantize + gather/matmul path; MLX 0.33.0 has no upstream
`nn.QuantizedSwitchLinear`, so only the explicit `QuantizedSwitchLinear` class
name is recognized (via duck typing; duck-typed modules without that class
name remain `QuantizedLinear` and 3D weights fail closed); `mlx-lm` `QuantizedSwitchLinear(global_scale=True)` uses per-expert
`global_scale` shape `(E,)` and fails closed because `mlx-nvfp4/v1` requires
scalar `()` (while `nn.quantize(..., mode="nvfp4")` on `mlx-lm` MoE sets
`global_scale=None` and is captured); unquantized `mlx_lm` `SwitchLinear` has
no `bits`/`group_size`/`mode` and is not recognized as a switch-linear leaf;
and E8M0 byte 254 (`2**127`) can overflow float32 for nonzero codes and fails
closed in reference dequantization and C++ while MLX yields `inf` (E8M0 `0xFF`
is rejected as NaN everywhere).

`trace_mlx_lm_step` wraps one `mlx-lm`-compatible prefill or decode step for a
caller-supplied model without importing `mlx_lm`, so it works on Windows
`mlx-cpu` as well as macOS/Linux. `prompt_tokens` must be 2D
`[batch, seq_len]` (array or nested integer sequence); 1D/empty sequences and
non-2D arrays fail closed. The upstream `mlx_lm` package and the
`inferref[mlx-lm]` extra remain macOS/Linux only because upstream imports the
POSIX-only `resource` module.
Use `granularity="region"` for nested container regions or
`granularity="module"` for `WholeModel` plus flat leaf modules only. Feed the
resulting trace into the normal alignment loop:

```powershell
inferref align init trace-mlx/ adapter.json --dir alignment/ --json
inferref align plan alignment/ --json
inferref align run alignment/ --boundary region:1 --json
inferref align narrow alignment/ --json
```

For tolerance decisions, remember InferRef has two MLX reference modes: the
FP32 Mathematical Reference (offline importer, `reference.py`, C++
`quantization.hpp`) for kernel math and bit-exact parity, and the MLX Native
Execution Reference (live frontend trace) for framework behavior and real
checkpoint parity. Compare fused FP16/BF16 dequant + FP32 DPAS kernels with
empirically calibrated ULP-aware tolerances rather than bit-exact equality
against the wrong mode; see the MLX affine contract §12.

## 7. Evaluation MCP alignment and verify loop

The blind evaluation proxy `evaluation_mcp.py` exposes 12 tools: 3 core tools
(`inferref_capabilities`, `inferref_context`, `inferref_run_engine`) plus 9
alignment/verification tools (`inferref_alignment_init`,
`inferref_alignment_plan`, `inferref_alignment_run`,
`inferref_alignment_status`, `inferref_alignment_summary`,
`inferref_alignment_narrow`, `inferref_alignment_note`,
`inferref_alignment_report`, `inferref_verify_patch`). A benchmark opts in with
an `alignment` block:

```json
"alignment": {
  "trace": "trace",
  "adapter": "adapter.json",
  "scenario": "scenario",
  "session_name": "alignment"
}
```

`trace` and `adapter` must be entries of `workspace_template`; `scenario` and
`session_name` are optional. The proxy addresses inputs only through opaque
`eval://alignment/{trace,adapter,scenario,session}` URIs. Single-testcase
benchmarks return `alignment_unavailable` / `required_tool_sequence` for
alignment calls; each `alignment_run` executes one boundary and consumes one
engine run (`limit != 1` returns `invalid_request`), and `verify_patch`
consumes one engine run. Responses are scrubbed of host paths and reference
payloads in full and `status_only` modes.

## Deeper docs

In the InferRef source repository:

- 0.15 MLX microscaling and MoE: `docs/spec/InferRef_0.15_MLX_Microscaling_and_MoE.md`
- 0.15 microscaling/MoE freeze: `docs/spec/InferRef_0.15_MLX_Microscaling_and_MoE_Contract.md`
- 0.14 MLX quantization and frontend: `docs/spec/InferRef_0.14_MLX_Quantization_and_Frontend.md`
- 0.14 MLX affine and evaluation MCP freeze: `docs/spec/InferRef_0.14_MLX_Affine_Contract.md`
- 0.13 quantization and Agent loop: `docs/spec/InferRef_0.13_Quantization_and_Agent_Loop.md`
- 0.13 2D alignment and Adapter v0.3: `docs/spec/InferRef_0.13_Alignment_2D_Adapter_v0.3.md`
- 0.13 Evaluation v0.3: `docs/spec/InferRef_0.13_Evaluation_v0.3.md`
- Agent Protocol v0.1: `docs/spec/InferRef_Agent_Protocol_v0.1.md`
- Scenario v0.1: `docs/spec/InferRef_Scenario_v0.1.md`
- 0.6 Contract Ecosystem: `docs/spec/InferRef_0.6_Contract_Ecosystem.md`
- EXTENDING: `docs/EXTENDING.md`
