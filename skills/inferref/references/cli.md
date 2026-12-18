# InferRef CLI and MCP reference

Every command accepts `--json` for agent and CI consumption, except `export`,
which always emits JSON. `agent run`, `agent compare`, `scenario run`, and
`suite run` stop at the first divergence by default; pass `--all-failures`
(where available) to compare everything. Plain `inferref compare` reports all
differences unless `--first-failure` is passed.

## Environment and runtime

- `inferref doctor [--device <cpu|cuda|xpu>] [--verify-plugins] [--json]` - prove
  the runtime and accelerator state before starting.
- Install: `uv pip install -e ".[torch,dev,agent]"`.

## Trace lifecycle

- `inferref trace <script> -o <trace-dir> [--capture-tensors <mode>] [--semantic-analysis] [--json]` -
  record a reference trace. Script arguments go after `--`.
- `inferref inspect <trace> [--tensor <value-id>] [-v] [--json]` - list operators,
  tensors, modules, and sources.
- `inferref analyze <trace> [--top <n>] [--json]` - summarise operator and region
  coverage.
- `inferref validate <trace> [--json]` - check Trace IR invariants.

## Regions

- `inferref region detect <trace> [--dry-run] [--detector <name>] [--replace] [-v] [--json]` -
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

- `inferref comparator list [--json]` - list built-in and discovered comparison plugins.
- `inferref comparator show <id> [--json]` - show one resolved comparator plugin.

`--comparator <id>` and `--comparison-config <json|file>` are accepted by
`compare`, `agent compare`, `agent run`, `agent run_scenario`, `scenario run`,
and `suite run`. The default comparator is `tensor/numeric/v1`.

`inferref compare <testcase> <output> --first-failure --json` includes
`diagnostic_fingerprints` on failing numeric comparisons in full mode. Each
fingerprint carries `pattern_id`, `confidence`, `root_cause_class`, and
`evidence`; `status_only` evaluation responses omit the field entirely.

## Agent operations

- `inferref agent capabilities [--json]` - formats, operations, and MCP tool names.
- `inferref agent context <artifact> [--json]` - compact trace/testcase summary.
- `inferref agent extract <trace> (--op <id> | --region <name>) -o <dir> [--name <name>] [--input-names <a,b,c>] [--output-names <x,y>] [--contract <contract-id>] [--json]`.
- `inferref agent compare <testcase> <engine-output> [--atol <f>] [--rtol <f>] [--ignore-stride] [--strict-layout] [--all-failures] [--first-failure] [--json]`.
- `inferref agent run <testcase> --adapter <adapter.json> [--runs-dir <dir>] [--atol <f>] [--rtol <f>] [--ignore-stride] [--strict-layout] [--all-failures] [--first-failure] [--json]`.
- `inferref agent run_scenario <scenario-dir> --adapter <adapter.json> [--runs-dir <dir>] [--state-mode reference|engine] [--compare-state] [--atol <f>] [--rtol <f>] [--ignore-stride] [--strict-layout] [--all-failures] [--first-failure] [--json]`.
- `inferref agent evaluate <benchmark> --agents <a,b> --report-dir <dir> [--arm <arms>] [--repeats <n>] [--randomize-order] [--claude-settings <path>] [--claude-model <model>] [--codex-config <json>] [--codex-model <model>] [--public-attestation <path>] [--diagnostic-mode <full | status_only>] [--json]` -
  run the blind repair benchmark with external coding Agents. `--arm` accepts
  `inferref_full`, `inferref_status_only`, and `no_inferref` (repeatable or
  comma-separated); `--repeats N` runs fresh trials per cell and
  `--randomize-order` shuffles with a deterministic seed. Reports are Evaluation
  v0.3 and formal attestations are Attestation v0.6 (0.5 remains readable).
  `--codex-config` supplies an isolated JSON object of Codex `-c` overrides for
  a local gateway.

## Scenario

- `inferref scenario validate <scenario-dir> [--allow-nonreproducible] [--json]`.
- `inferref scenario run <scenario-dir> --adapter <adapter.json> --runs-dir <dir> [--state-mode reference|engine] [--compare-state] [--allow-unsupported] [--fail-fast] [--atol <f>] [--rtol <f>] [--ignore-stride] [--strict-layout] [--all-failures] [--first-failure] [--json]`.

## Suite

- `inferref suite validate <suite.json> [--allow-nonreproducible] [--json]`.
- `inferref suite run <suite.json> --adapter <adapter.json> [--adapter <more.json> ...] --runs-dir <dir> [--allow-unsupported] [--fail-fast] [--json]`.
- `inferref suite report <suite-run.json> --output <report.html> [--json]`.

## Alignment Orchestrator

- `inferref align init <trace> <adapter> [--dir <dir>] [--name <id>] [--scenario <dir>] [--force] [--json]` -
  initialize an alignment session atomically; `--scenario` creates a 2D
  Step x Layer Alignment Session v0.2.
- `inferref align plan <session> [--trace <trace>] [--adapter <adapter>] [--json]` -
  inspect alignment candidates and recommendation.
- `inferref align run <session> [--limit <n>] [--boundary <id>] [--continue-on-fail] [--engine-revision <rev>] [--json]` -
  execute alignment boundaries against an engine adapter.
- `inferref align status <session> [--json]` -
  inspect session progress, boundary counts, and active failure.
- `inferref align summary <session> [--json]` -
  summarise alignment metrics, TFCM, and adoption ratio.
- `inferref align narrow <session> [--boundary <id>] [--json]` -
  compute smallest confirmed failing boundary and failure domain classification.
- `inferref align note <session> <boundary> <category> <text> [--author <name>] [--json]` -
  record human or agent manual note evidence.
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
- `inferref_compare_outputs(testcase, engine_output, atol, rtol, ignore_stride, strict_layout, first_failure)`.
  With `first_failure`/`--first-failure` in full mode, failing numeric
  comparisons include `diagnostic_fingerprints` (`pattern_id`, `confidence`,
  `root_cause_class`, `evidence`); `status_only` omits the field.
- `inferref_run_engine(testcase, adapter, runs_root, atol, rtol, ignore_stride, strict_layout, first_failure)`.
- `inferref_run_scenario(scenario, adapter, runs_root, state_mode, compare_state, atol, rtol, ignore_stride, strict_layout, first_failure)`.
- `inferref_alignment_init(trace, adapter, session_dir, name, force, scenario)`.
- `inferref_alignment_plan(session, trace, adapter)`.
- `inferref_alignment_run(session, adapter, limit, boundaries, continue_on_fail, engine_revision, external_testcase, fixture_kind, fixture_tags, comparator, atol, rtol, ignore_stride, strict_layout)`.
- `inferref_alignment_status(session)`.
- `inferref_alignment_summary(session)`.
- `inferref_alignment_narrow(session, boundary)`.
- `inferref_alignment_note(session, boundary, category, text, duration_minutes, milestone, target, author)`.
- `inferref_alignment_report(session, output, json_sidecar)`.
- `inferref_verify_patch(session, rebuild, include_neighbors)` - verify an
  engine patch, optionally rebuild via adapter v0.3 `build`, and report binary
  freshness, error delta, and neighbor regressions.

The blind evaluation proxy `evaluation_mcp.py` exposes only
`inferref_capabilities`, `inferref_context`, and `inferref_run_engine`; it does
not expose the alignment tools or `inferref_verify_patch`.

MCP roots are path-policy containment, not a sandbox. Exact root paths are host
policy and are never committed to the repository.
