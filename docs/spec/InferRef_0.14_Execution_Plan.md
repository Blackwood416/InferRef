# InferRef 0.14.0 execution plan (PM)

- Status: approved 2026-12-19
- Source scope: [InferRef_0.14_MLX_Quantization_and_Frontend.md](InferRef_0.14_MLX_Quantization_and_Frontend.md)
- Contract freeze: [InferRef_0.14_MLX_Affine_Contract.md](InferRef_0.14_MLX_Affine_Contract.md)
- Baseline: verified `0.13.2` (commit `3172d16`; PyPI and GitHub Release published)
- Release policy: `0.14.0` gate is **W1 + W2 + W3 + W4** plus documentation,
  skill and version alignment. `0.14.x` patches only for defects found after
  release.

This plan does not authorize an unreviewed release, tag or PyPI upload. Each
work package is implemented in an isolated worktree, reviewed by a separate
reviewer, merged into `main`, and verified before the next dependent package
starts. CI must be green before tagging.

## 1. Scope lock and decisions

| Milestone | Priority | Wave | Release rule |
| --- | --- | --- | --- |
| M1 MLX affine ABI, reference, contracts, C++ parity | P0 | 1 | 0.14.0 gate |
| M2 Offline MLX affine importer | P0 | 2 | 0.14.0 gate |
| M3 `inferref[mlx]` frontend, doctor, packaging | P0 | 3 | 0.14.0 gate |
| M4 `evaluation_mcp.py` tool parity | P0 | 2 (parallel) | 0.14.0 gate |
| Docs/skill/version/release alignment | P0 | 4 | 0.14.0 gate |

### 1.1 Frozen decisions

All implementation-level decisions are recorded in
[InferRef_0.14_MLX_Affine_Contract.md](InferRef_0.14_MLX_Affine_Contract.md).
Summary:

| ID | Decision | Summary | Blocks |
| --- | --- | --- | --- |
| D1 | MLX affine descriptor | `mlx-affine-uint4/v1`, `mlx-affine-uint8/v1`; `bias_value_id` optional field emitted only for MLX; per_group, axis non-negative, `group_size in {32,64,128}`, exact divisibility; `zero_point_value_id` null | W1, W2 |
| D2 | Parameter tensors | Trace scale/bias dtypes `float32`/`float16`/`bfloat16` (uint16 carrier), finite; `validate_registry` accepts those for MLX; importer results remain owned float32 | W1, W2, W3 |
| D3 | Reference math | `dequantize_mlx_affine` `q*s+b` float32; four `mlx_affine_linear_w{4,8}a16{,_bf16}` helpers; single nearest-even output round | W1, W2 |
| D4 | Contracts | 4 `linear/mlx-affine-*` contracts with `x`, `weight` -> `y`, scheme/storage/rank/shape validation | W1 |
| D5 | Capability tokens | `quantization/mlx-affine/v1` umbrella + `quantization/mlx-affine-uint{4,8}/v1/per_group` | W1 |
| D6 | C++ parity | `has_bias`/`bias_value_id`, `IsMlxAffine`, parser/validation, `DequantizeInputToFloat32` bit-exact vs Python goldens | W1 |
| D7 | Importer | LSB-first `uint32` unpack; strict mode/bits/group inference; minimal numpy-only safetensors reader; `import_mlx_affine_linear_testcase` -> `ExtractedTestcase`; lazy exports | W2 |
| D8 | MLX frontend | `compile_mlx_step_trace` module-level synthetic-op TracePackage with regions, `mx.eval` boundaries, class-level `__call__` dispatch hook, automatic `QuantizedLinear` quantization attachment; `trace_mlx_lm_step`; doctor `--frontend` + metal regex; platform extras with Windows `mlx-cpu` | W3 |
| D9 | Evaluation MCP | Keep 3 core `REQUIRED_TOOLS`; add `EVALUATION_TOOLS` (12); optional benchmark `alignment` block; opaque `eval://alignment/*` URIs; audit FSM; host-path/payload scrub; single-testcase benchmarks fail cleanly | W4 |

### 1.2 Compatibility constraints

- Do not bump `FORMAT_VERSION`, `QUANTIZED_FORMAT_VERSION`,
  `QUANTIZED_TESTCASE_VERSION`, `PACKED_TENSOR_FORMAT_VERSION`,
  `ENGINE_ADAPTER_VERSION`, `EVALUATION_VERSION` or `ATTESTATION_VERSION`.
- Existing non-MLX `QuantizationSpec.to_dict()` output must be byte-identical;
  `bias_value_id` appears only for MLX schemes.
- Core stays numpy-only; `inferref[mlx]`/`inferref[mlx-lm]` are optional extras
  (Python >= 3.11); no torch import in any MLX path.
- Fail closed on unsupported modes/bit widths/group sizes, missing
  biases/scales, bad shapes, non-finite values, unknown evaluation tools and
  host paths.

## 2. Work packages and file ownership

One writer per worktree. Shared-file hotspots (`quantization/spec.py`,
`reference.py`, `artifacts.py`, `contracts/builtin.py`,
`quantization/__init__.py`, `agent/evaluation.py`) are merged in the order
below; dependent branches are based on the merged predecessor, not on an
unmerged sibling.

### W0 — Planning, spec and contract freeze (Wave 0, done by PM)

Owner: PM/docs. Branch: `main` directly (docs only).

Deliverables:

1. Tracked `docs/spec/InferRef_0.14_MLX_Quantization_and_Frontend.md`.
2. `docs/spec/InferRef_0.14_MLX_Affine_Contract.md` (D1–D9).
3. This execution plan and `docs/index.md` links.

Acceptance gate: every arithmetic formula, wire field, helper name, audit
transition and file boundary needed by W1–W4 is present in the freeze doc; no
runtime code changed.

### W1 — M1 MLX affine ABI, reference, contracts, C++ parity (Wave 1, P0)

Owner: core worker. Branch `feat/0.14-m1-mlx-affine`. Depends on W0.

Exclusive files:

- `inferref/quantization/spec.py`
- `inferref/quantization/reference.py`
- `inferref/quantization/artifacts.py`
- `inferref/quantization/__init__.py` (new reference lazy exports only)
- `inferref/contracts/builtin.py`
- `cpp/include/inferref/quantization.hpp`
- `cpp/include/inferref/testcase.hpp` (narrow additive MLX affine dependency dtype/shape branch approved 2026-12-19: scale/bias dtypes in `{float32,float16,bfloat16}`, `ParameterValueIds()`/`Dependencies()` include bias; non-MLX paths unchanged)
- `cpp/examples/quantization_selftest/main.cpp`
- `scripts/generate_cpp_golden.py`
- `tests/fixtures/cpp_quantization_goldens/**` (regenerated)
- `tests/core/test_quantization_mlx_affine.py` (new)
- `tests/core/test_quantization_artifacts.py`
- `tests/core/test_contracts.py`
- `tests/core/test_contract_registry.py`
- `tests/core/test_cpp_quantization_goldens.py`
- `tests/core/test_quantization_scaled_fp8.py` (only if shared contract helper tests need additive cases)

Deliverables:

1. D1 descriptor validation/serialization in `spec.py`.
2. D2/D3 `dequantize_mlx_affine`, dispatch, four linear helpers, parameter
   dtype handling, lazy exports.
3. D4 four built-in contracts and validation.
4. D5 feature tokens and requirement derivation checks.
5. D6 C++ header parity + regenerated goldens + selftest positives/negatives.
6. Tests listed above; existing `0.13.2` tests stay green; C++ Release rebuild
   and `ctest` 6/6.

Acceptance gate: `pytest tests/core/test_quantization_mlx_affine.py tests/core/test_contracts.py tests/core/test_contract_registry.py tests/core/test_quantization_artifacts.py tests/core/test_cpp_quantization_goldens.py` green; C++ selftest golden comparison bit-exact; `ruff check` clean.

### W2 — M2 offline MLX affine importer (Wave 2, P0, depends W1)

Owner: importer worker. Branch `feat/0.14-m2-mlx-importer`. Depends on merged W1.

Exclusive files:

- `inferref/quantization/importers/mlx.py` (new)
- `inferref/quantization/importers/__init__.py`
- `inferref/quantization/__init__.py`
- `inferref/testcase/extract.py` (narrow additive `origin` keyword for `extract_operator` approved 2026-12-19 so importer testcases carry a stable origin instead of a deleted temp path; default unchanged)
- `tests/core/test_importer_mlx.py` (new)
- `tests/core/test_quantization_importers.py`
- `tests/fixtures/quantization_importers/builders.py` (additive MLX builders only)

Deliverables:

1. D7 `unpack_mlx_uint32_weight`, `import_mlx_affine_weight`,
   `import_mlx_affine_linear_testcase`, minimal `.safetensors` reader,
   `_finalize` bias support.
2. Lazy exports in `importers` and `quantization` (`import inferref.quantization`
   remains stdlib-only until an importer attribute is accessed).
3. Positive/negative tests: 4-bit/8-bit unpack vectors, fp32/fp16/bf16
   scale/bias handling, safetensors path, v0.4 testcase round-trip reload,
   fail-closed on 2/3/6-bit, non-affine modes, missing biases, bad shapes,
   ambiguous inference, non-finite parameters, input non-mutation.

Acceptance gate: focused importer tests + no-Torch subprocess test green;
`ruff check` clean; testcase reload passes standalone validation.

### W3 — M3 `inferref[mlx]` frontend, doctor, packaging (Wave 3, P0, depends W1+W2)

Owner: frontend worker. Branch `feat/0.14-m3-mlx-frontend`. Depends on merged W1+W2.

Exclusive files:

- `pyproject.toml` (extras + pytest marker only)
- `inferref/frontend/mlx/__init__.py` (new)
- `inferref/frontend/mlx/convert.py` (new)
- `inferref/frontend/mlx/hierarchical.py` (new)
- `inferref/frontend/mlx/mlx_lm.py` (new)
- `inferref/doctor.py`
- `inferref/cli/main.py` (`doctor --frontend` only)
- `tests/core/test_frontend_mlx_unit.py` (new, fake MLX, runs in core CI)
- `tests/core/test_doctor.py`
- `tests/mlx/test_frontend_mlx_integration.py` (new, `@pytest.mark.mlx`,
  skips cleanly without real mlx; optional env-gated real model test using
  `INFERREF_MLX_MODEL_DIR`; placed under `tests/mlx/` so the PyTorch
  `tests/frontend/conftest.py` importorskip does not block MLX-only CI)
- `tests/mlx/test_frontend_mlx_model.py` (optional, env-gated real
  Qwen3.5-0.8B checkpoint test; may be folded into the integration file)

Deliverables:

1. D8 packaging extras + marker.
2. `convert.py` (`mx.eval`, bfloat16 raw uint16 preservation, dtype mapping).
3. `hierarchical.py`: module/region synthetic-op TracePackage, class-level
   `__call__` dispatch hook with try/finally restore, `mx.eval` boundaries,
   automatic `QuantizedLinear` unpack + quantization attachment, region
   boundaries, manifest 1.0 when quantized, `validate_package` clean.
4. `mlx_lm.py`: guarded import, prefill/decode helper, no Metal-only calls.
5. `doctor.py`/CLI `--frontend {auto,pytorch,mlx,all}`, metal regex,
   `frontends` section, backend-missing detection; existing doctor tests green.
6. Fake-MLX unit tests cover end-to-end TracePackage -> `inferref alignment`
   init/plan/narrow on a small 2D-style fake hierarchy; quantization leaf
   attachment; bfloat16 preservation; `mx.eval` boundary calls; doctor flags.
7. Real `@pytest.mark.mlx` integration tests: real `mlx.nn.QuantizedLinear`
   4-bit/8-bit group_size 64 outputs match `dequantize`/linear helpers within
   tolerance; `mx.quantize` -> importer -> `dequantize` bit-exact vs
   `mx.dequantize`; real `mlx-cpu` on Windows.

Acceptance gate: `pytest tests/core/test_frontend_mlx_unit.py tests/core/test_doctor.py` green in core (no mlx); `pytest -m mlx tests/mlx/test_frontend_mlx_integration.py` green in `.scratch/mlx-venv`; `ruff check` clean.

### W4 — M4 `evaluation_mcp.py` tool parity (Wave 2, parallel with W2/W3)

Owner: agent worker. Branch `feat/0.14-m4-eval-mcp`. Depends on W0 only.

Exclusive files:

- `inferref/agent/evaluation.py`
- `inferref/agent/evaluation_mcp.py`
- `inferref/agent/evaluation_host.py` (only if workspace directory copy /
  protected paths need adjustment)
- `tests/agent/test_evaluation_mcp_parity.py` (new)
- `tests/agent/test_repair_evaluation.py` (minimal additive updates only)
- `examples/agent_eval/mlx_alignment_smoke/**` (optional fixture; not required
  if the parity test builds a temp benchmark)

Deliverables:

1. D9 `EVALUATION_TOOLS` (12), manifest `required_tools` compatibility, optional
   `alignment` block, `prepare_workspace` directory copy.
2. Opaque `eval://alignment/*` URIs and 9 `EvaluationSession` methods with
   access/build policy, budget accounting (`limit == 1` for evaluation
   `alignment_run`, one engine run per `verify_patch` action).
3. Audit FSM extension and state tracking (`alignment_initialized`,
   `alignment_ran`); existing three-tool audit semantics unchanged.
4. Response scrubber + status_only reductions; no host paths or reference
   payloads in any mode.
5. `evaluation_mcp.py` registration of all 12 tools, instructions and
   capabilities advertisement.
6. `tests/agent/test_evaluation_mcp_parity.py` covering all cases in freeze
   §10.4; existing agent tests green.

Acceptance gate: `pytest tests/agent/test_evaluation_mcp_parity.py tests/agent/test_repair_evaluation.py tests/agent/test_mcp_verify_patch.py tests/agent/test_alignment_mcp.py` green; `ruff check` clean.

### W5 — Docs, skill, version, release alignment (Wave 4, after W1–W4 merge)

Owner: docs worker or PM. Branch `docs/0.14-release`.

Exclusive files:

- `README.md` (absolute GitHub URLs only)
- `docs/index.md`
- `CHANGELOG.md`
- `docs/releases/0.14.0.md`
- `docs/DISTRIBUTION.md`
- `docs/AGENT_WORKFLOW.md`
- `skills/inferref/SKILL.md` and `skills/inferref/references/{adapter,protocol,cli,workflows}.md`
- `tests/core/test_doc_entrypoint_parity.py` (update expected tools/contracts/version refs)
- `pyproject.toml` (version `0.14.0` only; extras already from W3)
- `inferref/ir/version.py` (`INFERREF_VERSION = "0.14.0"`)

Deliverables:

1. Document `mlx-affine-uint4/v1`, `mlx-affine-uint8/v1`, four
   `linear/mlx-affine-*` contracts, `inferref[mlx]`/`inferref[mlx-lm]` install
   and platform notes (macOS Apple Silicon, Windows/Linux `mlx[cpu]` with
   Windows explicit `mlx-cpu`, Python >= 3.11), `inferref doctor --frontend`,
   MLX frontend workflow (`compile_mlx_step_trace`, `trace_mlx_lm_step`),
   updated evaluation MCP tool list (12 tools) and alignment/verify loop.
2. Keep skill contract parity gate green (new contract IDs in skill/docs).
3. Update `tests/core/test_doc_entrypoint_parity.py` for new contracts and
   evaluation tools if applicable.
4. `docs/releases/0.14.0.md` user-facing release notes with compatibility
   matrix and known limitations.
5. Version bump in both `pyproject.toml` and `inferref/ir/version.py`.

Acceptance gate: `scripts/check_agent_workflow_skill.py --repo .` OK; doc
parity tests green; `ruff check` clean; full `pytest` green; Python 3.10 core
green.

### W6 — CI and release (PM, after W5)

1. Add/verify CircleCI `mlx-windows` job (Python 3.12/3.13, `pip install -e ".[dev,mlx]"`,
   `pytest -m mlx tests/core tests/mlx -q`) in branch and tag workflows;
   verify branch CI 16→N jobs all green before tagging.
2. Build and validate distributions locally (`uv build`, `twine check`,
   `scripts/check_distributions.py --expected-version 0.14.0 --install`,
   `scripts/build_release_assets.py`).
3. Run real MLX model validation with `mlx-community/Qwen3.5-0.8B-4bit`
   (env `INFERREF_MLX_MODEL_DIR=.scratch/models/Qwen3.5-0.8B-4bit`) in
   `.scratch/mlx-venv`; record results.
4. Push `main`, wait for branch CI green, create annotated tag `v0.14.0`, wait
   for tag qualification green, create GitHub Release, download CI-built
   assets, verify SHA256SUMS, publish wheel/sdist to PyPI, verify from fresh
   Python 3.11 and 3.10 venvs outside the repo, then write/push the release
   status snapshot.

## 3. Review assignments

Every work package is reviewed by a separate reviewer subagent (read-only,
worktree commit) using `magpie/workbuddy-ai/deepseek-v4.1-flash-sg`. Reviewers
check the freeze contract, file ownership, fail-closed behavior, backward
compatibility, test adequacy and no-Torch/core invariants. BLOCK/MUST findings
are fixed before merge; SHOULD findings are fixed when small or recorded as
follow-up. Reviewer conclusions are recorded in the session before the next
dependent package starts.

## 4. Verification matrix

| Layer | Test file(s) | Environment | Key assertions |
| --- | --- | --- | --- |
| M1 Python ABI | `tests/core/test_quantization_mlx_affine.py`, `test_contracts.py`, `test_contract_registry.py`, `test_quantization_artifacts.py` | Core numpy-only (Win/Linux/macOS) | Spec validation valid/invalid, JSON round-trip without mutating non-MLX payloads, dequantize math uint4/uint8 × fp32/fp16/bf16, 4 linear contracts pass/fail-closed, feature tokens |
| M1 C++ parity | `tests/core/test_cpp_quantization_goldens.py`, `cpp/examples/quantization_selftest/main.cpp`, regenerated goldens | C++17 toolchain | `ParseQuantizationSpec` + `DequantizeInputToFloat32` bit-exact vs Python golden vectors for uint4/uint8, group_size {32,64,128}, fp32/fp16/bf16 |
| M2 Importer | `tests/core/test_importer_mlx.py`, `test_quantization_importers.py` | Core numpy-only | uint32 LSB-first unpack 4/8-bit, scale/bias dtype handling, safetensors path, v0.4 TestCase round-trip, fail-closed negatives, lazy exports |
| M3 Frontend (fake) | `tests/core/test_frontend_mlx_unit.py`, `tests/core/test_doctor.py` | Core numpy-only | Fake module hierarchy -> TracePackage 1.0 -> alignment 2D narrowing; QuantizedLinear leaf quantization; bfloat16 raw bytes; `mx.eval` at boundaries; doctor `--frontend`/metal regex |
| M3 Frontend (real) | `tests/mlx/test_frontend_mlx_integration.py` (`@pytest.mark.mlx`) | Windows/Linux `mlx[cpu]` or macOS; local `.scratch/mlx-venv` | Real QuantizedLinear 4/8-bit outputs match dequantize/linear helpers; `mx.quantize` -> importer -> dequantize bit-exact vs `mx.dequantize`; env-gated real Qwen3.5-0.8B-4bit checkpoint test |
| M4 Evaluation MCP | `tests/agent/test_evaluation_mcp_parity.py` | `inferref[agent]` | All 12 tools registered/audited/sanitized; no host-path/payload leakage; single-testcase benchmark clean errors; hierarchical benchmark narrow + verify_patch |
| Docs/parity | `tests/core/test_doc_entrypoint_parity.py`, `tests/docs`, `scripts/check_agent_workflow_skill.py` | Core | MCP tools, contracts, versions, CLI flags, README absolute links |
| Release | full pytest, Python 3.10 core, C++ ctest, ruff, build/install checks, branch/tag CI, post-publish venvs | All | No regressions; 0.14.0 artifacts verified |

## 5. Definition of done

- W1–W4 merged and reviewed with no open BLOCK/MUST.
- Full `pytest` green; Python 3.10 core green; C++ Release ctest 6/6 green.
- Fake-MLX unit suite green without mlx; real `@pytest.mark.mlx` suite green
  in `.scratch/mlx-venv`; real Qwen3.5-0.8B-4bit validation recorded.
- Branch CI green before tag; tag qualification green before upload.
- Docs/skill/README/version aligned to `0.14.0`; PyPI/GitHub Release published
  with CI-built assets and post-publish fresh-venv verification.
- Release status snapshot committed and pushed after publication.

## 6. Dispatch briefs

- **W1 brief**: Implement freeze §2–§7 (D1–D6). Files listed in §2 W1 only.
  Start with `spec.py` + `reference.py`, then `artifacts.py`/contracts, then
  C++ header/selftest/golden generation. Rebuild C++ Release and run focused
  tests; report exact commands/results and commit hash.
- **W2 brief**: Based on merged W1, implement freeze §8 (D7) and tests. Do not
  touch `spec.py`/`reference.py`/`contracts/builtin.py`; if W1 API is missing,
  report it. Verify no-Torch subprocess and testcase reload.
- **W3 brief**: Based on merged W1+W2, implement freeze §9 (D8), doctor/CLI,
  extras/marker, fake-MLX unit tests and `@pytest.mark.mlx` integration tests.
  Verify in `.scratch/mlx-venv` and optionally against
  `.scratch/models/Qwen3.5-0.8B-4bit`.
- **W4 brief**: Implement freeze §10 (D9) and parity tests on top of current
  `main` (independent of W1–W3). Keep existing evaluation tests green.
- **W5 brief**: After W1–W4 merge, implement freeze/release docs and version
  alignment (§2 W5), update parity tests, run skill check and full gates.
