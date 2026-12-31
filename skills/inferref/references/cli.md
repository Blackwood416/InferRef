# InferRef CLI and MCP reference

Every command accepts `--json` for agent and CI consumption, except `export`,
which always emits JSON. `agent run`, `agent compare`, `scenario run`, and
`suite run` stop at the first divergence by default; pass `--all-failures`
(where available) to compare everything. Plain `inferref compare` reports all
differences unless `--first-failure` is passed.

## Environment and runtime

- `inferref --version` - print the installed InferRef version and exit.
- `inferref doctor [--device <cpu|cuda|xpu|metal>] [--frontend <auto|pytorch|mlx|all>] [--verify-plugins] [--json]` -
  prove the runtime and accelerator state before starting. `--frontend`
  defaults to `auto` (reports available frontends without failing when only one
  is installed); `pytorch`, `mlx`, and `all` require the named frontend(s).
  `--device metal` requires a working Metal backend (MLX on macOS Apple
  Silicon).
- Install: `uv pip install -e ".[torch,dev,agent]"`. For MLX workflows install
  `inferref[mlx]` or `inferref[mlx-lm]` (Python 3.11 or newer; core stays
  3.10+). The `mlx` extra selects `mlx` on macOS Apple Silicon, `mlx[cpu]` on
  Linux, and `mlx` plus explicit `mlx-cpu` on Windows. The `mlx-lm` extra is
  available on macOS and Linux only (upstream `mlx_lm` imports the POSIX-only
  `resource` module on Windows).

## Trace lifecycle

- `inferref trace <script> -o <trace-dir> [--scope <module>] [--exclude <module>] [--capture-tensors <mode>] [--device <device>] [--max-ops <n>] [--max-capture-elements <n>] [--no-source-map] [--semantic-analysis] [--embed-source-text] [--path-mode <absolute|relative|redacted>] [--model-name <name>] [--seed <n>] [--json]` -
  record a reference trace. `--capture-tensors` defaults to `metadata` (pass
  `all` or `full` to save payloads for testcase extraction). Script arguments
  go after `--`.
- `inferref inspect <trace> [--tensor <value-id>] [-v|--verbose] [--no-sources] [--json]` - list operators,
  tensors, modules, and sources.
- `inferref analyze <trace> [--top <n>] [--json]` - summarise operator and region
  coverage.
- `inferref validate <trace> [--json]` - check Trace IR invariants.
- `inferref export <trace> [-o|--output <file>] [--json]` - export a trace as a single
  JSON document (writes to stdout unless `-o`/`--output` is passed; with `-o` and
  `--json`, prints a JSON acknowledgement object).

## Regions

- `inferref region detect <trace> [--dry-run] [--detector <name>] [--min-confidence <f>] [--replace] [-v|--verbose] [--json]` -
  recognise semantic regions such as Linear, RMSNorm, RoPE, and Attention.
- `inferref region list <trace> [--details] [--json]` - list regions, with
  boundary/reproducibility details when requested.
- `inferref region recommend <trace> [--top <n>] [--min-score <n>] [--json]` -
  score and rank regions for engine extraction.
- `inferref region create <trace> --name <name> (--from-op <id> --to-op <id> | --module <path> | --source-function <name>) [--semantic <label>] [--engine-op <kernel>] [--json]`.
- `inferref region delete <trace> <name> [--json]`.

## Testcases

- `inferref testcase extract <trace> (--op <id> | --region <name>) -o <dir> [--name <name>] [--input-names <a,b,c>] [--output-names <x,y>] [--contract <contract-id>] [--force] [--json]`.
- `inferref testcase dedup <trace> [--operator <name>] [--limit <n>] [--json]` -
  group operators into unique signatures.

## Contracts

- `inferref contract list [--json]` - list built-in and discovered contracts.
- `inferref contract show <contract-id> [--json]` - show one resolved contract.
- `inferref contract validate <file> [--json]` - validate a `.contract.json` file.

## Comparators

- `inferref compare <reference> <actual> [--quantization-mode <dequantized|raw_codes>] [--first-failure] [--comparator <id>] [--comparison-config <json|file>] [--atol <f>] [--rtol <f>] [--tolerance <file>] [--ignore-stride] [--strict-layout] [-v|--verbose] [--json | --json-summary]` -
  compare a reference trace or testcase directory against an engine trace or
  engine output directory. `--quantization-mode` selects the trace-only
  quantized comparison domain (`dequantized` by default, or `raw_codes`);
  `--tolerance` loads a per-dtype tolerance JSON file; `--json-summary` emits
  compact agent summary JSON (SPEC §9).
- `inferref comparator list [--json]` - list built-in and discovered comparison plugins.
- `inferref comparator show <id> [--json]` - show one resolved comparator plugin.

`--comparator <id>` and `--comparison-config <json|file>` are accepted by
`compare`, `agent compare`, `agent run`, `agent run_scenario`, `scenario run`,
and `suite run`. The default comparator is `tensor/numeric/v1`.

`inferref compare <testcase> <output> --first-failure --json` includes
`diagnostic_fingerprints` on failing numeric comparisons in full mode. Each
fingerprint carries `pattern_id`, `confidence`, `root_cause_class`, and
`evidence`; `status_only` evaluation responses omit the field entirely.

## Adapters

- `inferref adapter scaffold <testcase> [--language cpp] [-o|--output <dir>] [--runtime-bridge] [--json]` -
  generate a compilable adapter project from one standalone testcase
  (`--language` defaults to `cpp`, `-o`/`--output` defaults to `adapter/`, and
  `--runtime-bridge` generates a runtime bridge delegating to a `DebugInvoke`
  callback instead of `RunYourEngine`).

## Python-only MLX workflows

MLX has no dedicated CLI command; use the Python entry points and feed the
resulting trace or testcase into the normal CLI/alignment flow.

- `compile_mlx_step_trace(model, inputs, *, output_dir, step_id=..., output_name=..., granularity="region", include_leaf_quantization=True, layer_pattern=..., model_name=..., seed=None, mx=None)` -
  record a module/region-level `TracePackage` (synthetic
  `mlx.<kind>.module` operators, nested regions, `mx.eval` at boundaries,
  `bfloat16` preserved as raw uint16, automatic `QuantizedLinear`/
  `QuantizedEmbedding` affine attachment for all six bit widths
  `{2,3,4,5,6,8}` with `uint2`/`uint4` packed or `uint8` storage, plus
  `QuantizedLinear` microscaling modes `mxfp4`/`mxfp8`/`nvfp4` mapping to
  `mlx-mxfp4/v1`, `mlx-mxfp8/v1` and `mlx-nvfp4/v1`; `QuantizedEmbedding`
  remains affine-only). `QuantizedSwitchLinear` leaves (explicit
  `QuantizedSwitchLinear` class name; other duck-typed quantized leaves must
  be rank-2 `QuantizedLinear`, so 3D duck-typed leaves fail closed) capture 3D `[experts, out_features, in_features]` affine
  and microscaling weights with `axis=2`, preserve every dynamic input (`x`,
  expert `indices`, ...) with the weight last, and capture an optional nvfp4
  `global_scale` attribute as a scalar `float32` parameter. Microscaling
  leaves reject non-`None` `biases`, invalid bits/group sizes/ranks, E8M0
  `0xFF`, FP8 E4M3 NaN bytes and non-finite/non-scalar `global_scale`;
  unrecognized multi-input or wrong-rank quantized leaves fail closed. Tied
  `embed_tokens.as_linear` calls capture a distinct `LMHead`/`QuantizedLinear`
  leaf sharing the embedding quantization. Quantized traces use
  `format_version` `1.0`; plain traces use `0.1`. Module/region-level only (no
  op-level `mlx.core` interception); `granularity="region"` keeps nested
  container regions, while `granularity="module"` captures `WholeModel` plus
  flat leaf modules only.
- `trace_mlx_lm_step(model, prompt_tokens, *, cache=None, output_dir, ...)` -
  `mlx-lm`-compatible prefill/decode step helper that wraps the caller-supplied
  model without importing `mlx_lm`, so it works on Windows `mlx-cpu` as well as
  macOS/Linux. `prompt_tokens` must be 2D `[batch, seq_len]` (array or nested
  integer sequence); 1D/empty sequences and non-2D arrays fail closed. The
  upstream `mlx_lm` package and the `inferref[mlx-lm]` extra remain macOS/Linux
  only because upstream imports the POSIX-only `resource` module.
- Offline MLX affine importer: `inferref.quantization.importers.mlx` exposes
  `unpack_mlx_uint32_weight`, `import_mlx_affine_weight`,
  `import_mlx_affine_linear_testcase`, and `read_safetensors` (lazy exports
  also from `inferref.quantization`). Supported bit widths are
  `{2, 3, 4, 5, 6, 8}` with storage `uint2` packed for 2-bit, `uint4` packed
  for 4-bit, and `uint8` for 3/5/6/8-bit; non-power-of-two widths unpack a
  contiguous little-endian LSB-first bit stream. Layout inference spans
  `{2,3,4,5,6,8} × {32,64,128}`; omitting both `bits` and `group_size` can be
  ambiguous when two candidate pairs share the same `bits * group_size`
  product (0.14.3 adds pairs such as 4-bit/32 vs 2-bit/64 and 3-bit/64 vs
  6-bit/32; 4-bit/64 vs 8-bit/32 already existed in 0.14.0). Pass explicit
  `bits`/`group_size` from `config.json`;
  ambiguity fails closed. Imported results and v0.4 testcases preserve native
  `float32`/`float16`/`bfloat16` scale/bias wire dtypes;
  `unpack_mlx_uint32_weight` unpacks large weights in bounded chunks;
  `read_safetensors` validates offsets for all standard safetensors dtypes
  while only requiring supported dtypes on selected tensors. The resulting
  testcase uses a v0.4 contract and a stable `mlx-affine-importer[:prefix]`
  origin. All twelve helpers
  `mlx_affine_linear_w{2,3,4,5,6,8}a16{,_bf16}` have matching
  `linear_mlx_affine_w{2,3,4,5,6,8}a16{,_bf16}_reference` aliases. For fused
  kernels, calibrate tolerances between the FP32 Mathematical Reference and
  live MLX traces as documented in the MLX affine contract §12.
- Offline MLX microscaling importer: `import_mlx_microscaling_weight` and
  `import_mlx_microscaling_linear_testcase` (lazy exports from
  `inferref.quantization` and `inferref.quantization.importers`). `mode` is
  required: `mxfp4` (4-bit/group 32/E8M0 `uint8` scales), `mxfp8`
  (8-bit/group 32/E8M0 `uint8` scales) or `nvfp4` (4-bit/group 16/FP8 E4M3
  scales, optional finite scalar `float32` `global_scale` with distinct
  `global_scale_value_id`). Inputs are raw NumPy `(weight, scales)` arrays or a
  safetensors path with non-empty `layer_prefix` selecting `<prefix>.weight`
  and `<prefix>.scales` (no `biases` tensor required). Saved v0.4 testcases
  preserve native scale wire dtypes (`uint8` for mxfp4/mxfp8, `float8_e4m3fn`
  for nvfp4), write optional nvfp4 `global_scale` as a scalar `float32`
  parameter, allocate distinct value IDs, and use the stable origin
  `mlx-microscaling-importer[:prefix]`. E8M0 `0xFF`, FP8 E4M3 NaN bytes,
  invalid group sizes, non-finite `global_scale`, and `global_scale` on
  mxfp4/mxfp8 fail closed. Real MLX `float8_e4m3fn` scales are stored as `U8`
  raw bytes in safetensors; selected `F8_E4M3` scale entries fail closed per
  frozen D5.
- MLX microscaling reference helpers: `FP4_E2M1_TABLE`, `decode_e8m0_scale`,
  `dequantize_mlx_microscaling`, the six
  `mlx_{mxfp4,mxfp8,nvfp4}_linear_w{4,8,4}a16{,_bf16}` helpers and matching
  `linear_mlx_*_reference` aliases. `switch_linear_mlx_reference` handles MoE
  3D weights for affine and microscaling schemes. C++ `quantization.hpp` and
  `testcase.hpp` mirror the microscaling ABI bit-for-bit (E8M0 decode, FP4
  table, nvfp4 `global_scale` arithmetic, microscaling parameter validation,
  and `DequantizeExpertSliceToFloat32` for sparse MoE expert-slice
  dequantization).

## Agent operations

- `inferref agent capabilities [--json]` - formats, operations, and MCP tool names.
- `inferref agent context <artifact> [--json]` - compact trace/testcase summary.
- `inferref agent extract <trace> (--op <id> | --region <name>) -o <dir> [--name <name>] [--input-names <a,b,c>] [--output-names <x,y>] [--contract <contract-id>] [--json]`.
- `inferref agent compare <testcase> <engine-output> [--atol <f>] [--rtol <f>] [--ignore-stride] [--strict-layout] [--all-failures] [--first-failure] [--json | --json-summary]`.
- `inferref agent run <testcase> --adapter <adapter.json> [--runs-dir <dir>] [--atol <f>] [--rtol <f>] [--ignore-stride] [--strict-layout] [--all-failures] [--first-failure] [--json | --json-summary]`.
- `inferref agent run_scenario <scenario-dir> --adapter <adapter.json> [--runs-dir <dir>] [--state-mode reference|engine] [--compare-state] [--atol <f>] [--rtol <f>] [--ignore-stride] [--strict-layout] [--all-failures] [--first-failure] [--json | --json-summary]`.
- `inferref agent evaluate <benchmark> --agents <a,b> --report-dir <dir> [--arm <arms>] [--repeats <n>] [--randomize-order] [--claude-settings <path>] [--claude-model <model>] [--codex-config <json>] [--codex-model <model>] [--public-attestation <path>] [--diagnostic-mode <full | status_only>] [--json]` -
  run the blind repair benchmark with external coding Agents. `--arm` accepts
  `inferref_full`, `inferref_status_only`, and `no_inferref` (repeatable or
  comma-separated); `--repeats N` runs fresh trials per cell and
  `--randomize-order` shuffles with a deterministic seed. Reports are Evaluation
  v0.3 and formal attestations are Attestation v0.6 (0.5 remains readable).
  `--codex-config` supplies an isolated JSON object of Codex `-c` overrides for
  a local gateway. A benchmark may declare an optional `alignment` block
  (`trace`, `adapter`, optional `scenario`, optional `session_name`) to expose
  the 12-tool evaluation MCP alignment/verify loop through opaque
  `eval://alignment/*` URIs.

## Scenario

- `inferref scenario validate <scenario-dir> [--allow-nonreproducible] [--json]`.
- `inferref scenario run <scenario-dir> --adapter <adapter.json> --runs-dir <dir> [--state-mode reference|engine] [--compare-state] [--allow-unsupported] [--fail-fast] [--atol <f>] [--rtol <f>] [--tolerance <file>] [--ignore-stride] [--strict-layout] [--all-failures] [--first-failure] [--json | --json-summary]`.

## Suite

- `inferref suite validate <suite.json> [--allow-nonreproducible] [--json]`.
- `inferref suite run <suite.json> --adapter <adapter.json> [--adapter <more.json> ...] --runs-dir <dir> [--allow-unsupported] [--fail-fast] [--tolerance <file>] [--json | --json-summary]`.
- `inferref suite report <suite-run.json> --output <report.html> [--json]`.

## Alignment Orchestrator

`inferref alignment` is a top-level alias for `inferref align` with the same
subcommands and flags (for example, `inferref alignment init` and
`inferref alignment status`). The same subcommand tree is also available under
`inferref agent align` and `inferref agent alignment`.

- `inferref align init <trace> <adapter> [--dir <dir>] [--name <id>] [--scenario <dir>] [--force] [--json]` -
  initialize an alignment session atomically; `--scenario` creates a 2D
  Step x Layer Alignment Session v0.2.
- `inferref align plan <session> [--trace <trace>] [--adapter <adapter>] [--json]` -
  inspect alignment candidates and recommendation.
- `inferref align run <session> [--limit <n>] [--boundary <id>] [--subject <id>] [--continue-on-fail] [--engine-revision <rev>] [--testcase <dir>] [--fixture-kind <kind>] [--fixture-tag <tag>] [--json]` -
  execute alignment boundaries against an engine adapter (`--subject` is a
  single-boundary alias; `--testcase`, `--fixture-kind`, and repeatable
  `--fixture-tag` run an explicit external testcase fixture).
- `inferref align status <session> [--json]` -
  inspect session progress, boundary counts, and active failure.
- `inferref align summary <session> [--json]` -
  summarise alignment metrics, TFCM, and adoption ratio.
- `inferref align narrow <session> [--boundary <id>] [--json]` -
  compute smallest confirmed failing boundary and failure domain classification.
- `inferref align note <session> <boundary> <category> <text> [--duration-minutes <n>] [--milestone <tag>] [--target <id>] [--override-domain <domain>] [--candidate-id <id>] [--author <name>] [--json]` -
  record human or agent manual note evidence (including optional debugging
  duration, milestone tag, target/candidate hypothesis ID, or classification
  override domain).
- `inferref align report <session> [--output <report.md>] [--json-sidecar <report.json>] [--json]` -
  generate markdown and JSON sidecar alignment reports.
- `inferref align verify-patch <session> [--rebuild] [--no-neighbors] [--adapter <adapter.json>] [--json]` -
  verify the active failing boundary and neighbors after an engine patch;
  `--rebuild` runs the adapter's opt-in build hook and the JSON output carries
  `binary_changed`, unchanged-binary warning, error delta, first-failure
  movement, and neighbor regressions.

## MCP tools

Start the server with `inferref-mcp --read-root <workspace> --write-root <runs>`
(repeatable; write roots default to read roots).

- `inferref_capabilities()` - discover formats, operations, and MCP tools.
- `inferref_context(path)` - summarise and validate a trace or testcase.
- `inferref_extract_testcase(trace, output, region|op_id, name, input_names, output_names, contracts)`.
- `inferref_compare_outputs(testcase, engine_output, comparator, comparison_config, atol, rtol, ignore_stride, strict_layout, first_failure)`.
  With `first_failure`/`--first-failure` in full mode, failing numeric
  comparisons include `diagnostic_fingerprints` (`pattern_id`, `confidence`,
  `root_cause_class`, `evidence`); `status_only` omits the field.
- `inferref_run_engine(testcase, adapter, runs_root, comparator, comparison_config, atol, rtol, ignore_stride, strict_layout, first_failure)`.
- `inferref_run_scenario(scenario, adapter, runs_root, state_mode, compare_state, comparator, comparison_config, atol, rtol, ignore_stride, strict_layout, first_failure)`.
- `inferref_alignment_init(trace, adapter, session_dir, name, force, scenario)`.
- `inferref_alignment_plan(session, trace, adapter)`.
- `inferref_alignment_run(session, adapter, limit, boundaries, continue_on_fail, engine_revision, external_testcase, fixture_kind, fixture_tags, comparator, comparison_config, atol, rtol, ignore_stride, strict_layout)`.
- `inferref_alignment_status(session)`.
- `inferref_alignment_summary(session)`.
- `inferref_alignment_narrow(session, boundary)`.
- `inferref_alignment_note(session, boundary, category, text, duration_minutes, milestone, target, author)`.
- `inferref_alignment_report(session, output, json_sidecar)`.
- `inferref_verify_patch(session, rebuild, include_neighbors)` - verify an
  engine patch, optionally rebuild via adapter v0.3 `build`, and report binary
  freshness, error delta, and neighbor regressions.

The blind evaluation proxy `evaluation_mcp.py` exposes 12 tools: the 3 core
tools (`inferref_capabilities`, `inferref_context`, `inferref_run_engine`) plus
the 9 alignment/verification tools (`inferref_alignment_init`,
`inferref_alignment_plan`, `inferref_alignment_run`,
`inferref_alignment_status`, `inferref_alignment_summary`,
`inferref_alignment_narrow`, `inferref_alignment_note`,
`inferref_alignment_report`, `inferref_verify_patch`). Alignment access uses
opaque `eval://alignment/{trace,adapter,scenario,session}` URIs; single-testcase
benchmarks return structured `alignment_unavailable` /
`required_tool_sequence` errors, each `alignment_run` executes one boundary
and consumes one engine run (`limit != 1` returns `invalid_request`), and
`verify_patch` consumes one engine run. Responses are scrubbed of host paths
and reference payloads in full and `status_only` modes.

MCP roots are path-policy containment, not a sandbox. Exact root paths are host
policy and are never committed to the repository.
