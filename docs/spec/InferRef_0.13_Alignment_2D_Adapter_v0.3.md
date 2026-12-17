# InferRef 0.13 2D alignment, adapter v0.3, verify_patch and diagnostics freeze

- Status: approved for Wave 2 (2026-12-17)
- Applies to: M5.1–M5.4; execution plan D7.
- Source: [InferRef_0.13_Quantization_and_Agent_Loop.md](InferRef_0.13_Quantization_and_Agent_Loop.md)
  §9.

## 1. Alignment session v0.2 (`Step x Layer`)

### 1.1 Wire records

- `ALIGNMENT_FORMAT_VERSION` remains `"0.1"` for existing sessions;
  `ALIGNMENT_READ_VERSIONS = ("0.1", "0.2")`.
- A v0.2 snapshot has `format_version = "0.2"` and
  `session_version = "0.2"`. v0.1 snapshots omit `session_version` and remain
  byte-readable.
- A v0.2 snapshot carries a required `scenario` object:

```json
"scenario": {"path": "<resolved scenario directory>", "tree_sha256": "<sha256>"}
```

  `tree_sha256` is the existing `alignment.hashing.tree_sha256` of the scenario
  directory. The trace reference in `source` remains the hierarchical trace
  used for spatial narrowing. `target` remains the adapter reference.
- `AlignmentStore.initialize(..., scenario_path=..., scenario_digest=...)`
  creates v0.2 when a scenario is supplied; without it, it creates v0.1.
  `alignment_init` / `inferref_alignment_init` and `align init` accept an
  optional `scenario` path.

### 1.2 Boundary IDs and state

- Temporal boundary: `step:<step_id>` (the exact scenario step id).
- Spatial boundary at an isolated step:
  `step:<step_id>|region:<region_id>` for stored trace regions and
  `step:<step_id>|operator:<op_id>` for leaf operators.
- `snapshot.boundaries` entries for these IDs carry at least
  `{"state": "verified|failing|untested|unsupported|stale"}` and may carry
  `step`, `region`, `state_sha256` (hash of step inputs plus carried state).
- Step boundary evidence hashes both the step testcase inputs and the carried
  state tensors after the step; a changed state digest makes old step evidence
  stale.

### 1.3 Two-phase deterministic narrowing

1. **Temporal phase:** Given ordered steps `t = 0..T-1` with step 0 verified
   (passing) and step T-1 failing, probe the midpoint of the still-unbounded
   interval, rounding up on a two-step interval (`(low + high + 1) // 2`).
   Repeat until the interval collapses to `(t*-1 verified, t* failing)`.
   For `T = 16`, at most `ceil(log2(16)) + 1 = 5` step probes are needed.
2. **Spatial phase:** At `t*`, run the existing 0.12 serial-prefix midpoint
   search over the hierarchical trace's ordered regions/layers. Probe IDs are
   `step:<t*>|region:<region_id>` (or `|operator:<id>` at leaves). For a
   28-layer serial chain, at most `ceil(log2(28)) + 2 = 7` spatial probes are
   expected; the acceptance fixture must isolate `(step=11, layer=19)` in at
   most `5 + 6 = 11` total boundary evaluations.
3. **Minimal testcase:** Once `(t*, r*)` is isolated, produce a testcase plan
   for that step/region and materialize carried state from step `t* - 1` when
   the scenario state slots exist. The plan records `step`, `region`,
   `testcase_path` (when materialized), and `state_inputs`; missing carried
   state fails closed with a structured diagnostic rather than running a
   state-corrupted testcase.
4. **MCP/CLI:** `inferref_alignment_plan` and `inferref_alignment_narrow`
   automatically dispatch on `session_version`: v0.1 keeps the existing
   response shape; v0.2 adds `two_d` fields
   `{phase, next_probe, isolated_step, isolated_region, boundary_evaluations,
   minimal_testcase}` while retaining the legacy `narrowing`/`classification`
   fields.

## 2. Engine adapter v0.3

### 2.1 Manifest

`ENGINE_ADAPTER_VERSION = "0.3"`, `ENGINE_ADAPTER_READ_VERSIONS =
("0.1", "0.2", "0.3")`. Versions 0.1 and 0.2 remain readable and keep their
existing capability rules. v0.3 requires the same capabilities as v0.2 and
adds two optional fields:

- `binary_paths`: non-empty unique string array of executable/shared-library
  paths, resolved relative to `adapter.working_directory()` when relative.
  Each path must be a regular file; missing paths, directories, symlinks and
  escaping paths fail closed before engine launch.
- `build`: optional object with exact keys:
  - `argv`: non-empty string array, executed with `shell=False`;
  - `cwd`: optional string relative to the adapter directory (default adapter
    directory);
  - `timeout_s`: optional positive finite number, default 300.

`build` is never run automatically by `run_engine`, `run_scenario` or
`alignment_run`; it runs only when an explicit build request (`rebuild=True`)
is made. The build cwd must satisfy the host read/write path policy when one
is supplied.

### 2.2 Binary fingerprint and engine identity

`binary_paths` produces a deterministic composite SHA-256:

```text
sha256(canonical_json({
  "format": "inferref-binary-fingerprint/v1",
  "files": [{"path": <normalized path>, "sha256": <file sha256>}, ...]
}))
```

Files are sorted by normalized path string. `resolve_engine_identity` binds
this fingerprint into `engine_identity` automatically:
`{"kind": "binary", "revision": "sha256:<first 16 hex>", "dirty": false,
"path_sha256": <full digest>, "files": {path: sha256}}`. The existing git/file
identity fallback remains for adapters without `binary_paths`.

## 3. `inferref_verify_patch` MCP tool

Inputs:

- `session`: alignment session path (required);
- `rebuild`: boolean, default `false`;
- `include_neighbors`: boolean, default `true`.

Behavior:

1. Load and validate the session; resolve the adapter and failing boundary from
   the session snapshot/narrowing. If no active failure exists, return a
   structured `invalid_request` error.
2. If `rebuild=true`, run adapter `build` once. Build failure returns an error
   response with bounded stdout/stderr and never launches the engine.
3. Recompute the binary fingerprint (or engine identity when no `binary_paths`)
   and compare it with the latest failing evidence. Set `binary_changed` and
   add an explicit warning when the fingerprint is unchanged.
4. Run the failing boundary plus its immediate upstream parent and immediate
   downstream children in one batch invocation when the adapter declares
   `batch_execution`; otherwise use the existing sequential path. Preserve
   existing evidence/audit rules.
5. Return `data` with:
   - `binary_changed: bool`;
   - `warning: str | null` (unchanged-binary warning);
   - `previous_status: str | null` and `current_status: str`;
   - `max_abs_error_before: float | null`, `max_abs_error_after: float | null`,
     `error_ratio: float | null` (after / before when before > 0);
   - `first_failure_moved: bool`;
   - `regressions: list[{boundary, previous_status, current_status}]` for
     previously passing neighbors that now fail/error;
   - `neighbor_results: list[{boundary, status}]` in deterministic order.

## 4. Structured diagnostic fingerprints

`inferref/compare/diagnostics.py` provides a deterministic, numpy-only
classifier:

```python
classify_failure(reference, actual, *, group_size=None, tolerance=None)
    -> list[dict]
```

Each entry has `pattern_id`, `confidence` (0..1), `root_cause_class`, and
`evidence` (exact slices/indices/ratios). Patterns, in priority order:

| Pattern ID | Heuristic | Root-cause class |
| --- | --- | --- |
| `nan_inf_propagation` | actual has non-finite where reference is finite | uninitialized/overflow |
| `sign_inversion` | high correlation with `-reference` or alternating half sign flip | rotation/zero-point/subtraction sign |
| `group_boundary_periodic` | error spikes align modulo `group_size` or cross row boundaries | scale/zero-point/block offset |
| `single_slice_localized` | error confined to one head/expert/batch/sequence slice | dispatch/stride/position |
| `tail_padding_only` | interior matches; divergence only in final `k < 8` elements | SIMD tail/sub-byte padding |
| `uniform_scale_drift` | near-constant multiplicative ratio `actual/reference` | missing scale/eps/epilogue |

No pattern is emitted when no heuristic fires; no root cause is invented.
Diagnostics attach to `compare --first-failure --json` and `full`-mode MCP
outputs. They are strictly omitted from `status_only` evaluation responses
(including nested diagnostics fields).

## 5. Acceptance tests

- 16-step x 28-layer stateful fixture: temporal + spatial probes isolate
  `(step=11, layer=19)` in at most 11 boundary evaluations; 0.1 sessions and
  responses remain unchanged.
- Adapter v0.3: binary fingerprint changes after rebuild; missing/escaping
  paths fail closed; build failure returns bounded diagnostics without engine
  launch; 0.1/0.2 adapters remain readable.
- `verify_patch`: unchanged binary warning, rebuild changes fingerprint, one
  batch launch for failing + neighbor boundaries, exact delta/regression fields.
- Diagnostics: each pattern has positive/negative fixtures; existing M4 bug
  shapes (`rope_sign`, `nf4_block_scale_offset`, `kv_cache_index_stride`) map to
  expected patterns; `status_only` responses contain no diagnostic fields.
