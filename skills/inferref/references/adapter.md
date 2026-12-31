# Engine Adapter v0.3

An adapter is executable JSON configuration that maps one trusted engine binary
to the InferRef testcase ABI. InferRef passes the command directly to the OS
with `shell=False`; shell syntax is never executed. Adapter `0.1` and `0.2`
remain readable; `0.3` adds `binary_paths` and the opt-in `build` hook.

## JSON shape

```json
{
  "format": "inferref-engine-adapter",
  "format_version": "0.3",
  "name": "rope-numpy",
  "target_device": "cpu",
  "capabilities": {
    "device_types": ["cpu"],
    "dtypes": ["float32", "float16", "bfloat16"],
    "max_rank": 8,
    "features": ["multiple_outputs", "strided_inputs"]
  },
  "command": [
    "{python}",
    "rope_numpy.py",
    "{testcase}",
    "--output",
    "{output}"
  ],
  "binary_paths": ["build/rope_engine"],
  "build": {
    "argv": [
      "{python}",
      "{adapter_dir}/build_engine.py",
      "--output",
      "{adapter_dir}/build/rope_engine"
    ],
    "cwd": ".",
    "timeout_s": 120
  },
  "cwd": ".",
  "timeout_seconds": 60,
  "max_output_chars": 65536
}
```

Required: `format`, `format_version`, `name`, `target_device`, `capabilities`,
and a non-empty string-array `command`. Optional: `cwd`, `environment`,
`timeout_seconds`, `max_output_chars`, `max_artifact_bytes`,
`max_artifact_files`, `binary_paths`, and `build`.

A working copy-paste example lives at
`examples/engine_sim/rope_numpy.adapter.json` (engine:
`examples/engine_sim/rope_numpy.py`). It reads `.irtensor` inputs, computes the
reference operation, and writes `.irtensor` outputs.

## Placeholders

| Placeholder | Value |
| --- | --- |
| `{testcase}` | Absolute standalone testcase directory. |
| `{output}` | Absolute, fresh per-run engine output directory. |
| `{adapter_dir}` | Absolute directory containing the adapter JSON. |
| `{python}` | Absolute interpreter running InferRef. |

The command/environment must reference `{testcase}` and `{output}`. `build.argv`
and `build.cwd` expand only `{python}` and `{adapter_dir}`. InferRef also sets
`INFERREF_TESTCASE` and `INFERREF_OUTPUT` in the child environment for
single-testcase runs, and `INFERREF_BATCH_MANIFEST` and `INFERREF_BATCH_OUTPUT`
for `batch_execution` runs (naming the batch manifest path and batch output
root; per-item paths come from the manifest). Escape literal braces as `{{` and
`}}`.

## `binary_paths` and `build` (v0.3)

- `binary_paths` is an optional array of relative paths resolved inside the
  adapter directory. Every listed file is hashed into a composite SHA-256
  fingerprint and automatically bound into the alignment evidence
  `engine_revision`. Symlink/reparse-point escapes and missing files fail closed
  before the engine is launched.
- `build` is an opt-in object with `argv` (non-empty string array), optional
  `cwd` (relative to the adapter directory; must not escape it), and optional
  `timeout_s` (positive finite number). It is executed with `shell=False` and
  path-policy checks on the build working directory. `build.argv` must not use
  arbitrary placeholders beyond `{python}` and `{adapter_dir}`.
- `build` is never run by `run_engine`, `run_scenario`, or `alignment_run`. It
  runs only when the caller explicitly requests a rebuild:
  - MCP: `inferref_verify_patch(rebuild=True)`;
  - CLI: `inferref align verify-patch <session> --rebuild`;
  - Python: `verify_patch(..., rebuild=True)`.
  Without `--rebuild`, verification reports an unchanged binary fingerprint and
  a warning when the adapter's binary identity did not change.

## Capabilities

`capabilities` declares what the engine supports before a process is started:

- `device_types` - e.g. `cpu`, `cuda`, `xpu`.
- `dtypes` - stable InferRef dtype names the engine supports.
- `max_rank` - maximum tensor rank.
- `features` - optional subset of `multiple_outputs`, `strided_inputs`,
  `alias_effects`, `mutation_effects`, `batch_execution`, plus 0.13
  quantization feature tokens:
  - `quantization/kv-cache/v1`
  - `quantization/lut-q2/v1` (and granularity form `quantization/lut-q2/v1/per_block`)
  - `quantization/scaled-fp8/v1`
  - `quantization/w8a8-int32-accum/v1`
  - MLX affine (0.14.3+ full bit widths): `quantization/mlx-affine/v1`
    (umbrella) and `quantization/mlx-affine-uint{2,3,4,5,6,8}/v1/per_group`.
    Schemes use storage `uint2` packed for 2-bit, `uint4` packed for 4-bit,
    and `uint8` for 3/5/6/8-bit; code ranges are scheme-aware and fail closed
    for 3/5/6-bit. The twelve MLX contracts
    `linear/mlx-affine-w{2,3,4,5,6,8}a16/v1` and
    `linear/mlx-affine-w{2,3,4,5,6,8}a16-bf16/v1` derive the matching
    per-group token plus the contract ID. Since 0.14.2, imported v0.4 MLX
    testcases preserve native `float32`/`float16`/`bfloat16` scale/bias
    parameter dtypes, so declare every parameter dtype the engine loads. For
    tolerance policy, distinguish the FP32 Mathematical Reference (offline
    importer / kernel math, bit-exact) from the MLX Native Execution Reference
    (live frontend trace); calibrate fused FP16/BF16-dequant + FP32-DPAS
    kernels empirically (MLX affine contract §12).
  - MLX microscaling (0.15.0): `quantization/mlx-microscaling/v1` (umbrella) and
    `quantization/mlx-mxfp4/v1/per_group`,
    `quantization/mlx-mxfp8/v1/per_group`,
    `quantization/mlx-nvfp4/v1/per_group`. Schemes are `mlx-mxfp4/v1`
    (`uint4`, group 32, E8M0 `uint8` scales), `mlx-mxfp8/v1`
    (`float8_e4m3fn`, group 32, E8M0 `uint8` scales) and `mlx-nvfp4/v1`
    (`uint4`, group 16, `float8_e4m3fn` scales, optional scalar `float32`
    `global_scale_value_id`). The six linear contracts
    `linear/mlx-{mxfp4-w4a16,mxfp8-w8a16,nvfp4-w4a16}{,-bf16}/v1` derive the
    matching per-scheme token plus the contract ID; imported v0.4 testcases
    carry scale wire dtypes `uint8` or `float8_e4m3fn` and optional scalar
    `float32` `global_scale`, with no bias parameter, so declare those dtypes.
  - MoE switch-linear (0.15.0): `moe/mlx-switch-linear/v1` combined with
    `quantization/mlx-affine/v1` or `quantization/mlx-microscaling/v1` for the 18 contracts
    `moe/mlx-switch-linear-affine-w{2,3,4,5,6,8}a16{,-bf16}/v1` and
    `moe/mlx-switch-linear-{mxfp4-w4a16,mxfp8-w8a16,nvfp4-w4a16}{,-bf16}/v1`.
    They take `x`, integer `indices` (`int32`/`uint32`/`int64`) and a 3D
    `[experts, out_features, in_features]` quantized weight with `axis=2` and
    no bias input.
- `contracts` - optional list of versioned contract IDs the engine supports.
- `contract_capabilities` - per-contract refinements. Each refinement's
  `dtypes`, `max_rank`, and `features` must be a subset of the global
  capabilities, and every refined contract must appear in `contracts`.

A mismatch between a testcase's derived requirements and these declarations
produces `unsupported` before process creation.

## Engine output contract

Read `testcase.json` from `{testcase}` and decode boundary tensors from the
payload paths (`.irtensor` header plus canonical contiguous payload). Write one
`.irtensor` per declared output using the output role name:
`<name>.irtensor`, `outputs/<name>.irtensor`, or `tensor_<value_id>.irtensor`.
An optional `manifest.json` with an `outputs` array of `{name, payload}` entries
is also accepted.

## Trust boundary

An adapter names a process to execute and is therefore trusted code. The runner
is timeout/output/artifact controlled, not a general-purpose sandbox. Never put
secrets in command arguments: the expanded argv is recorded. Pass secrets
through environment variables instead; environment keys are recorded but values
are redacted. Only expose adapters approved by the user or engine workspace.
