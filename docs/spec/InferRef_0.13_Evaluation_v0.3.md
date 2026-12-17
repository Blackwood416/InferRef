# InferRef 0.13 Evaluation v0.3 and Attestation 0.6 Freeze (D8)

- Status: frozen 2026-12-17 for W5a/W5b/W5c
- Source scope: [InferRef_0.13_Quantization_and_Agent_Loop.md](InferRef_0.13_Quantization_and_Agent_Loop.md) §10
- Related: [InferRef_0.13_Execution_Plan.md](InferRef_0.13_Execution_Plan.md) D8 and W5a–W5c

This document freezes the evaluation v0.3 report schema, three-arm behavior,
repeat/randomization rules, `no_inferref` checker interface and attestation 0.6
digest. Existing evaluation 0.2 and attestation 0.5 remain readable.

## 1. Versions and compatibility

- `EVALUATION_VERSION = "0.3"`; `EVALUATION_READ_VERSIONS = ("0.2", "0.3")`.
  Existing 0.2 benchmark manifests continue to load unchanged; new benchmark
  manifests may use 0.3.
- Evaluation report format is `inferref-agent-evaluation-report` version
  `"0.3"`. Report version 0.2 remains readable by verification helpers.
- Attestation format is `inferref-agent-evaluation-attestation` version
  `"0.6"`; attestation 0.5 remains readable. New attestations always use 0.6.
- All existing report/attestation fields stay; v0.3 fields are additive.

## 2. Arms

`--arm` accepts a comma-separated list or repeated flag with values:

- `inferref_full`: existing evaluation MCP server with `diagnostic_mode="full"`.
- `inferref_status_only`: existing evaluation MCP server with
  `diagnostic_mode="status_only"`.
- `no_inferref`: no MCP server; host-provided CLI checker only (§4).

Default arm is `inferref_full`. The existing `--diagnostic-mode` option remains
accepted for backward compatibility: if `--arm` is omitted, `full` maps to
`inferref_full` and `status_only` maps to `inferref_status_only`. If both
`--arm` and `--diagnostic-mode` are supplied, they must agree; a mismatch fails
closed with `invalid_arm_selection`.

Each trial report entry includes `arm`, `trial_index` (0-based) and
`randomized_position` (execution order index). `inferref_full` and
`inferref_status_only` use the existing `EvaluationSession` audit and tool
sequence rules. `no_inferref` uses the §4 checker audit and skips the benchmark
`required_tools` MCP check; protected-file hashes, editable paths, workspace
integrity, visible/holdout execution and success policy remain identical.

## 3. Repeats, randomization and aggregates

- `--repeats N`: integer `>= 1`, default `1`. Each `(agent, arm, repeat)` gets a
  fresh isolated trial directory and fresh workspace copy; no state is reused.
- `--randomize-order`: boolean, default false. When false, execution order is
  `agents` order, then `arms` order, then repeat ascending. When true, the
  trial descriptor list is shuffled with `random.Random(seed)` where `seed` is
  the unsigned 64-bit integer from the first 8 bytes (big-endian) of
  `sha256(f"{benchmark.id}:{','.join(agents)}:{','.join(arms)}:{repeats}")`.
  The seed is recorded in the report as `randomization_seed` (or `null` when
  false).
- Report gains top-level `arms`, `repeats`, `randomize_order`,
  `randomization_seed`, `aggregates`. `agents` remains the per-trial list.
- Aggregates are one object per `(benchmark, agent, arm)` cell:

```json
{
  "benchmark": "<id>",
  "agent": "<name>",
  "arm": "<arm>",
  "trials": 3,
  "passed": 3,
  "pass_rate": 1.0,
  "engine_runs": {"median": 2.0, "q1": 1.5, "q3": 2.5},
  "wall_seconds": {"median": 12.0, "q1": 10.0, "q3": 15.0},
  "tokens": {
    "reported_trials": 3,
    "input": {"median": 100.0, "q1": 90.0, "q3": 120.0},
    "output": {"median": 20.0, "q1": 15.0, "q3": 25.0},
    "total": {"median": 120.0, "q1": 105.0, "q3": 145.0}
  }
}
```

- Quantiles use linear interpolation (`numpy.percentile(..., method="linear")`)
  over the sorted trial values; median is the 50th percentile. `tokens` is
  `null` when no trial reported token usage. Values are rounded to 6 decimals.
- `acceptance.required_passes = benchmark.success.required_agent_passes *
  repeats * len(arms)`; `acceptance.passed` counts passing trials; top-level
  `status` is `"pass"` iff `passed >= required_passes` and host integrity is
  unchanged. `acceptance` additionally lists `arms`, `repeats` and per-cell
  `aggregates` summaries.
- `--public-attestation` requires all arms/trials to have intact evidence;
  formal attestation is refused if any trial's evidence changed or is invalid.

## 4. `no_inferref` arm interface

For each `no_inferref` trial the host creates a fresh trial root containing:

- `workspace/`: editable copy of the benchmark workspace template (same
  protected paths and hashes as MCP arms).
- `check.py`: host-owned read-only checker script (outside `workspace/`).
- `audit.jsonl`: sealed checker audit stream.

The agent is launched with **no MCP server** in its command/config. Its prompt
is the benchmark `TASK.md` plus this fixed preamble (with absolute resolved
paths substituted):

```text
You are running the no_inferref ablation arm. No InferRef MCP tools are available.
Edit only engine.py. To test your current engine, run:
    python <trial_root>/check.py --engine <trial_root>/workspace/engine.py
The checker prints PASS or FAIL and enforces the engine-run budget.
```

Checker contract:

- Invocation: `python check.py --engine <workspace>/engine.py`. Reject an
  engine path outside `<trial_root>/workspace` with `ERROR: path_not_allowed`
  and exit code 3.
- Runs the benchmark's visible case with the same `case_arrays`/`execute_case`
  host logic and same `max_engine_runs` budget.
- On success prints exactly one status line: `PASS`, `FAIL`,
  `BUDGET_EXHAUSTED`, or `ERROR: <reason>`; exit code 0 for PASS, 1 for FAIL,
  2 for BUDGET_EXHAUSTED, 3 for ERROR. It never prints tensor values, metrics,
  diagnostics, coordinates or holdout data.
- Every invocation appends one JSONL record to `audit.jsonl`:
  `{"tool":"inferref_cli_check","operation":"run_engine","status":"ok"|"fail"|"error","engine_runs":<n>,"diagnostic_codes":[...]}`,
  where `engine_runs` increments by 1 on every executed run and is unchanged on
  path/budget rejection. At exit the checker writes the terminal
  `session_footer` with `record_count` and `records_sha256` using the existing
  sealed-audit digest rule (sha256 over the exact prior record lines).
- The host verifies `audit.jsonl` with a dedicated loader: UTF-8 JSONL, valid
  footer count/digest, `tool="inferref_cli_check"`, `operation="run_engine"`,
  continuous monotonic `engine_runs` deltas of 0 or 1, no runs beyond
  `max_engine_runs`, and rejected runs carry exactly one of
  `path_not_allowed`/`budget_exhausted`. Invalid audit fails closed.
- `max_wall_seconds` is enforced by the host subprocess timeout as in MCP arms.
- The host still runs the final visible and all holdout reruns on the candidate
  engine and checks protected-file hashes; holdouts are never exposed to the
  agent.

## 5. Attestation 0.6

Attestation 0.6 keeps every 0.5 field and adds:

- top-level `arms`, `repeats`, `randomize_order`, `randomization_seed`,
  `aggregates`;
- per-agent entry `arm`, `trial_index`, `randomized_position`, `prompt_sha256`
  (sha256 of the exact prompt UTF-8 bytes);
- top-level `attestation_sha256`: sha256 of the canonical JSON of the
  attestation object with `attestation_sha256` removed, using sorted keys,
  separators `(",", ":")`, `ensure_ascii=False`, UTF-8.
- `verify_attestation_digest(attestation)` recomputes the digest and rejects a
  0.6 attestation with a missing/mismatched digest; 0.5 attestations remain
  accepted without a digest. `report_json_sha256` remains the sha256 of the
  written `report.json`.
- Formal attestation requires valid worker evidence, clean repository, intact
  evaluator/benchmark/runtime, valid runner/model evidence for every trial
  (including `no_inferref`), and unchanged external files. `no_inferref` has no
  MCP server in its command; its runner evidence records the checker command
  and absence of MCP configuration.

## 6. W5 acceptance tests

- Fake drivers exercise `inferref_full`, `inferref_status_only`, and
  `no_inferref`; `no_inferref` command/config contains no MCP server, checker
  prints only PASS/FAIL, enforces budget/path policy, and sealed audit validates.
- `--repeats 3` with `--randomize-order` produces fresh trial roots, the exact
  seed/order, valid per-cell aggregates (pass rate, median/IQR engine runs,
  wall time, tokens or null), and a valid attestation 0.6 digest.
- Attestation 0.5 and report 0.2 remain readable; mismatched/refused formal
  evidence fails closed.
- Existing M4 evaluation/audit invariants remain green.
