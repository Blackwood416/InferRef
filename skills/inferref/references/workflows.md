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

Record a trace with semantic analysis:

```powershell
inferref trace examples/mini_llama/run_trace.py -o trace/ --semantic-analysis --json
```

Find the region that contains the failing kernel:

```powershell
inferref analyze trace/ --json
inferref inspect trace/ --json
inferref region detect trace/ --dry-run --json
inferref region detect trace/ --json
```

Project the region into a standalone testcase (replace `<region>` with a
detected name, and pass `--contract` when the operation has one):

```powershell
inferref agent extract trace/ --region <region> -o cases/<region> --input-names query,key,cos,sin --output-names q_embed,k_embed --contract rope/rotate-half/v1 --json
```

Isolate the failure against the numpy reference engine:

```powershell
inferref agent run cases/<region> --adapter examples/engine_sim/rope_numpy.adapter.json --runs-dir runs --json
```

If the extracted testcase is not reproducible, re-trace with full capture
(`--capture-tensors full`) and re-extract.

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

## Deeper docs

- [0.13 quantization and Agent loop](../../../docs/spec/InferRef_0.13_Quantization_and_Agent_Loop.md)
- [0.13 2D alignment and Adapter v0.3](../../../docs/spec/InferRef_0.13_Alignment_2D_Adapter_v0.3.md)
- [0.13 Evaluation v0.3](../../../docs/spec/InferRef_0.13_Evaluation_v0.3.md)
- [Agent Protocol v0.1](../../../docs/spec/InferRef_Agent_Protocol_v0.1.md)
- [Scenario v0.1](../../../docs/spec/InferRef_Scenario_v0.1.md)
- [0.6 Contract Ecosystem](../../../docs/spec/InferRef_0.6_Contract_Ecosystem.md)
- [EXTENDING](../../../docs/EXTENDING.md)
