# Agent protocol envelopes

Every operation returns one self-describing envelope:

```json
{
  "protocol": {"format": "inferref-agent-response", "version": "0.1"},
  "operation": "run_engine",
  "status": "pass",
  "data": {},
  "diagnostics": [],
  "next_actions": []
}
```

## Status semantics

| Status | Meaning | Agent action |
| --- | --- | --- |
| `ok` | discovery/inspection succeeded | read `data` and `next_actions` |
| `pass` | validation/extraction/execution succeeded | stop or move to the next case |
| `fail` | domain found a mismatch or non-reproducible artifact | fix the first divergence and rerun |
| `error` | adapter/process/protocol failure | inspect `data.execution` (stderr, command, cwd) and the diagnostics code |

`fail` is a valid domain result, not a protocol error. `error` always carries at
least one structured diagnostic.

## `diagnostics` and `next_actions`

- `diagnostics` - array of `{severity, code, message}` records explaining a
  failure. Match on the stable `code`, not the message text.
- `next_actions` - array of `{operation, reason, ...}` records recommending the
  next protocol call. Follow the first entry unless the local context says
  otherwise.

## `diagnostic_fingerprints` (0.13, full mode)

In full-mode `compare_outputs`, `run_engine`, `compare --first-failure --json`,
and full-mode MCP responses, a failing numeric comparison can carry
`diagnostic_fingerprints`: an array of deterministic fingerprint objects:

```json
{
  "pattern_id": "sign_inversion",
  "confidence": 0.71,
  "root_cause_class": "math_semantics",
  "evidence": {
    "change_count": 447,
    "aligned_count": 65,
    "unaligned_count": 447
  }
}
```

Fingerprints are emitted only on failing numeric comparisons, never for passing
comparisons or non-numeric checks. The six pattern IDs are
`nan_inf_propagation`, `sign_inversion`, `group_boundary_periodic`,
`single_slice_localized`, `tail_padding_only`, and `uniform_scale_drift`.
In `status_only` mode (including `inferref_status_only` evaluation arms) the
entire field is omitted; only PASS/FAIL status, artifact names, output role
names, and execution status remain.

## `run_engine` examples

Pass:

```json
{"operation": "run_engine", "status": "pass", "data": {"status": "pass", "comparison": {"status": "pass"}}, "next_actions": []}
```

Fail (numerical mismatch):

```json
{"operation": "run_engine", "status": "fail", "data": {"status": "mismatch", "comparison": {"first_failure": {"name": "q_embed"}}}, "next_actions": [{"operation": "modify_engine", "reason": "Fix the first comparison divergence and rerun this adapter."}]}
```

Error (process failure):

```json
{"operation": "run_engine", "status": "error", "diagnostics": [{"severity": "error", "code": "execution_error", "message": "Engine adapter did not complete successfully."}]}
```

## Scenario reports

`run_scenario` puts an `inferref-scenario-run` v0.1 report in `data`. Scenario
statuses are `pass`, `fail`, `error`, `partial`, and `unsupported`; the envelope
maps `pass` to `pass`, `fail` to `fail`, and everything else to `error`. Each
step embeds the complete adapter run record, `state_status` (`ok`,
`not_applicable`, `not_compared`, `state_missing`, `state_shape_mismatch`,
`state_dtype_mismatch`, `state_mismatch`), and input/output binding maps. Read
`data.steps` to find the first non-pass step.

## MLX frontend traces and errors

`compile_mlx_step_trace` and `trace_mlx_lm_step` produce standard
`TracePackage` artifacts that feed `inferref align init` and
`inferref agent context` like any other trace; they are not separate protocol
operations.
Quantized leaves attach MLX affine descriptors for all six bit widths
`{2,3,4,5,6,8}` (storage `uint2` packed for 2-bit, `uint4` packed for 4-bit,
`uint8` for 3/5/6/8-bit) and fail closed on invalid bit width, group size,
mode or missing attributes; scheme-aware code ranges reject 3/5/6-bit codes
above `2**bits - 1`. The offline importer (`import_mlx_affine_weight`/
`import_mlx_affine_linear_testcase`) raises `QuantizationError` for ambiguous
omitted `bits`/`group_size` when candidate pairs share the same
`bits * group_size` product (for example 4-bit/32 vs 2-bit/64 or 3-bit/64 vs
6-bit/32); pass explicit `bits`/`group_size`.
Configuration errors (non-2D prompt tokens, multi-input or non-2D MoE
quantized leaves) raise `HierarchicalTraceError` before an envelope is
produced. Since 0.14.2 `trace_mlx_lm_step` does not import `mlx_lm` (it works
on Windows `mlx-cpu` with a compatible model), and tied
`embed_tokens.as_linear` calls are captured as a distinct `LMHead`/
`QuantizedLinear` leaf. See the MLX affine contract §12 for reference-mode and
tolerance guidance.

## MCP tool surface (15 tools)

The full `inferref-mcp` server registers these 15 tools:

- Core: `inferref_capabilities`, `inferref_context`,
  `inferref_extract_testcase`, `inferref_compare_outputs`,
  `inferref_run_engine`, `inferref_run_scenario`.
- Alignment and verification: `inferref_alignment_init`,
  `inferref_alignment_plan`, `inferref_alignment_run`,
  `inferref_alignment_status`, `inferref_alignment_summary`,
  `inferref_alignment_narrow`, `inferref_alignment_note`,
  `inferref_alignment_report`, `inferref_verify_patch`.

`inferref_alignment_init` accepts an optional `scenario` directory for
Alignment Session v0.2 (2D Step x Layer). `inferref_verify_patch` takes
`session`, `rebuild` (default `false`), and `include_neighbors` (default
`true`), and returns `binary_changed`, warning, previous/current status, error
delta, first-failure movement, and neighbor regressions.

### Evaluation proxy boundary

`evaluation_mcp.py` is a separate blind evaluation proxy. In 0.14.x it exposes
12 tools: the 3 core tools (`inferref_capabilities`, `inferref_context`,
`inferref_run_engine`) plus the 9 alignment and verification tools
(`inferref_alignment_init`, `inferref_alignment_plan`,
`inferref_alignment_run`, `inferref_alignment_status`,
`inferref_alignment_summary`, `inferref_alignment_narrow`,
`inferref_alignment_note`, `inferref_alignment_report`,
`inferref_verify_patch`). `capabilities()` advertises all 12 tools and reports
`evaluation.alignment_available` plus `evaluation.alignment_uris`.

Alignment inputs are addressed only through opaque URIs:

- `eval://alignment/trace`
- `eval://alignment/adapter`
- `eval://alignment/scenario` (optional)
- `eval://alignment/session`

A benchmark enables alignment with an optional manifest block (format_version
stays `0.3`):

```json
"alignment": {
  "trace": "trace",
  "adapter": "adapter.json",
  "scenario": "scenario",
  "session_name": "alignment"
}
```

`trace` and `adapter` must be covered by `workspace_template`; `scenario` and
`session_name` are optional. `candidate.required_tools` must contain the core
three tools and may include any of the 12 evaluation tools.

Single-testcase benchmarks (no `alignment` block) return clean structured
errors: `alignment_init` reports `alignment_unavailable`, and other alignment
or verification calls report `required_tool_sequence` until initialization
succeeds. Each `alignment_run` executes one boundary and consumes one engine
run; a caller-supplied `limit != 1` returns `invalid_request` without consuming
a run. `verify_patch` consumes one engine run. Full-mode and `status_only`
responses are recursively scrubbed of host paths and reference payloads, and
the audit state machine validates all 12 tools, including budget exhaustion.
