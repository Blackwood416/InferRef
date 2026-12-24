# InferRef 0.15.0 execution plan (PM)

- Status: approved 2026-12-24; W1-W4 complete for `0.15.0` (W4b release/docs alignment on `feat/0.15.0-release`)
- Source scope: [InferRef_0.15_MLX_Microscaling_and_MoE.md](InferRef_0.15_MLX_Microscaling_and_MoE.md)
- Contract freeze: [InferRef_0.15_MLX_Microscaling_and_MoE_Contract.md](InferRef_0.15_MLX_Microscaling_and_MoE_Contract.md)
- Baseline: verified `0.14.3` (release commit `afa9c00`, tag `v0.14.3`)
- Release policy: `0.15.0` gate is **W1 + W2 + W3 + W4** plus documentation,
  skill, version alignment, green branch/tag CI, and outside-repo PyPI
  validation.

Each wave runs in an isolated worktree, is reviewed by an independent reviewer
(`magpie/workbuddy-ai/deepseek-v4.1-flash-sg`), merged into `main` only after
review, and the dependent wave is based on the merged `main`.

## 1. Scope lock

| Wave | Milestone | Priority | Depends on |
| --- | --- | --- | --- |
| W1 | M1 Microscaling ABI, reference, 6 linear contracts, C++ parity, goldens | P0 | W0 |
| W2 | M2 Offline microscaling importer + v0.4 testcase writer | P0 | W1 |
| W3 | M3 MoE `QuantizedSwitchLinear` reference, 18 MoE contracts, affine frontend capture | P0 | W1 |
| W4 | M4 Frontend microscaling wiring, real-MLX parity, 0.15.0 docs/version/release | P0 | W2, W3 |

W2 and W3 are parallel-friendly after W1. File ownership is fixed in the
contract freeze; W3 must not edit `inferref/quantization/__init__.py` (owned
by W2).

## 2. Frozen decisions summary

All details are in the contract freeze. Summary:

| ID | Decision | Blocks |
| --- | --- | --- |
| D1 | `mlx-mxfp4/v1` (uint4, g32), `mlx-mxfp8/v1` (float8_e4m3fn, g32), `mlx-nvfp4/v1` (uint4, g16); optional `global_scale_value_id` only on nvfp4, emitted only when set; dependencies scale(+global_scale); fail-closed validation | W1, W2, W4 |
| D2 | `FP4_E2M1_TABLE`; `decode_e8m0_scale` (`0xFF` reject, `0 -> 2^-127` exact); FP8 E4M3 decode reject NaN; nvfp4 `inv = float32(gs / 2688)`, `fp4 * (scale * inv)` exact order; `dequantize_mlx_microscaling`; 6 linear helpers + 6 aliases | W1, W2, W4 |
| D3 | 6 linear microscaling contracts; 18 MoE switch-linear contracts (12 affine + 6 microscaling); capabilities `quantization/mlx-microscaling/v1` + 3 per-group tokens + `moe/mlx-switch-linear/v1`; built-in count 57 | W1, W3 |
| D4 | C++ parser/fields/IsMlxMicroscaling/DecodeE8M0/FP4 table/global_scale arithmetic bit-exact; selftest positives/negatives; deterministic goldens | W1 |
| D5 | `import_mlx_microscaling_weight` and `import_mlx_microscaling_linear_testcase`; raw numpy + safetensors (`weight`, `scales`, no required biases); scale wire dtype uint8/float8_e4m3fn; stable origin; `_finalize` microscaling support | W2 |
| D6 | `switch_linear_mlx_reference` sparse active-expert dequantization, broadcast indices, optional bias, single output round; `QuantizedSwitchLinear` frontend capture preserving all dynamic inputs and 3D spec axis=2; unrecognized multi-input quantized module still fails closed | W3 |
| D7 | Frontend microscaling modes for QuantizedLinear 2D / QuantizedSwitchLinear 3D; scales wire dtype; nvfp4 optional scalar float32 global_scale; real MLX bit-exact dequantize parity and gather_qmm parity; 0.15.0 docs/version/release | W4 |

## 3. Acceptance gates

- W1: focused core tests (`test_quantization_mlx_microscaling.py`,
  `test_contracts.py`, `test_contract_registry.py`,
  `test_quantization_artifacts.py`, `test_cpp_quantization_goldens.py`,
  `test_doc_entrypoint_parity.py`) pass; C++ Release build + ctest 6/6 +
  quantization selftest golden comparison bit-exact; ruff clean.
- W2: `test_importer_mlx.py` + fixture builders + testcase validation tests
  pass; full `tests/core tests/agent` pass; ruff clean.
- W3: `test_mlx_moe.py` + updated contract/registry/frontend unit tests pass;
  full `tests/core tests/agent` pass; ruff clean.
- W4: fake-MLX + real-MLX (`@pytest.mark.mlx` with local `.scratch/mlx-venv`)
  pass; full pytest pass; ruff/skill check; C++ tests; branch CI 17/17 and tag
  qualification 25/25; GitHub Release assets hashes verified; PyPI publish;
  outside-repo fresh venv validation (Python 3.10/3.11 + Python 3.13
  `inferref[mlx]`).

## 4. Completion record (W1-W4)

All implementation waves are complete on `feat/0.15.0-release` (base
`1154ae9`); `main` is untouched until release review. Frozen decisions D1-D7
were not altered.

| Wave | Commit(s) | Delivered | Focused coverage |
| --- | --- | --- | --- |
| W1 | `a0e4811`, `14c5956` (merge `121490f`) | M1 microscaling ABI, reference math, 6 linear contracts, C++ parity and goldens | `test_quantization_mlx_microscaling.py` (16 tests), `test_cpp_quantization_goldens.py` (13 tests; 6 new microscaling cases, 110 total), C++ selftest/ctest 6/6 |
| W2 | `0a33422` (merge `6651817`) | M2 offline microscaling importer and v0.4 testcase writer | `test_importer_mlx.py` (59 tests), importer fixture builders |
| W3 | `e68b069` (merge `cd7666b`) | M3 MoE `QuantizedSwitchLinear` reference, 18 contracts, affine frontend capture | `test_mlx_moe.py` (17 tests), contract registry/contracts updates |
| W4a | `1154ae9` | M4 frontend microscaling leaf capture and real-MLX parity suite | `test_frontend_mlx_unit.py` (53 tests), `tests/mlx/test_mlx_microscaling_integration.py` (7 `@pytest.mark.mlx` tests) |
| W4b | release alignment commit | 0.15.0 version/docs/skill/spec status alignment, release notes, CHANGELOG, README and parity/skill checks | `test_doc_entrypoint_parity.py`, `test_distributions.py`, `scripts/check_agent_workflow_skill.py`, full core/agent suites |

Built-in contract count is 57 (33 prior + 6 linear microscaling + 18 MoE).
Real-MLX M4 tests live in `tests/mlx/test_mlx_microscaling_integration.py`
rather than extending `tests/mlx/test_frontend_mlx_integration.py` (the §9
shorthand in the frozen contract was not edited; this note records the actual
layout). Actual branch/tag CI, GitHub Release, PyPI publication and the
post-release status snapshot remain the supervisor's post-merge steps.
