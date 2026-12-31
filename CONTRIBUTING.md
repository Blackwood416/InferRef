# Contributing to InferRef

Start with [the documentation index](docs/index.md) and [extension guide](docs/EXTENDING.md).
For a bug report, include the InferRef version, OS/Python version, `inferref doctor`
output, a minimal command and fixture, and expected versus actual output. Remove
credentials, private model weights, and proprietary trace payloads before sharing.

## Development

```bash
git clone https://github.com/Blackwood416/InferRef.git
cd InferRef
uv venv --seed
uv pip install -e ".[dev]"
uv run --no-sync python -m pytest tests/core
```

Install `.[torch,dev]` to run `tests/frontend`, or `.[agent,dev]` for MCP tests.
HF model integrations need the `hf` or `qwen35` extra; accelerator tests need
their documented hardware. Do not turn a missing environment into a pass claim.
Slow, C++, and `@pytest.mark.benchmark` timing tests are excluded by default;
run slow core tests explicitly with
`uv run --no-sync python -m pytest tests/core -m "slow and not cpp"`, run
C++ pytest integration tests with
`uv run --no-sync python -m pytest tests/core tests/agent/test_cpp_lut_benchmark.py -m cpp`,
and run timing microbenchmarks on demand with
`uv run --no-sync python -m pytest tests -m benchmark`.

Before submitting, run the relevant tests, the full core suite,
`uv run --no-sync python -m pytest tests/docs`,
`uv run --no-sync ruff check inferref tests scripts .circleci examples corpus`,
`uv run --no-sync mypy inferref scripts .circleci corpus`,
`uv run --no-sync mypy --explicit-package-bases --namespace-packages examples`,
`uv run --no-sync mypy --platform win32 inferref scripts .circleci corpus`,
`uv run --no-sync mypy --platform win32 --explicit-package-bases --namespace-packages examples`,
`uv run --no-sync python .circleci/check_ci.py mypy-ratchet --max-suppressed 0`,
and `uv run --no-sync python scripts/check_agent_workflow_skill.py`.
For C++ changes, configure with warnings as errors and run CTest:
`cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DINFERREF_CPP_WERROR=ON`,
`cmake --build cpp/build --config Release`, and
`ctest --test-dir cpp/build --output-on-failure -C Release`.
For packaging changes, follow [distribution checks](docs/DISTRIBUTION.md).

### Environment variables

Runtime adapters receive `INFERREF_TESTCASE` / `INFERREF_OUTPUT` (and
`INFERREF_BATCH_MANIFEST` / `INFERREF_BATCH_OUTPUT` for `batch_execution`,
documented in `skills/inferref/references/adapter.md`). Development, CI,
example, and optional hardware test suites also read these `INFERREF_*`
variables:

| Variable | Purpose |
| --- | --- |
| `INFERREF_REQUIRE_CPP_TESTS` | Set to `1`/`true`/`yes` so `-m cpp` pytest runs fail instead of skipping when CMake or a C++ compiler is unavailable. |
| `INFERREF_CPP_BUILD_DIR` | Reuse an existing C++ CMake build directory during `-m cpp` pytest runs. |
| `INFERREF_CPP_QUANTIZATION_SELFTEST` | Override the path to the `inferref_quantization_selftest` binary in C++ quantization tests. |
| `INFERREF_CPP_SOURCE_DIR` | Path to `cpp/` used by `add_subdirectory` CMake consumer smoke checks in CI. |
| `INFERREF_CPP_INCLUDE` | Path to `cpp/include` for scaffolded C++ adapters and the `cpp_lut_q2_kernel` eval benchmark. |
| `INFERREF_CXX` | Override the C++ compiler command used by `examples/agent_eval/cpp_lut_q2_kernel/prepare.py`. |
| `INFERREF_ACCELERATOR` | Require a specific accelerator backend (e.g. `cuda` or `xpu`) in `tests/frontend/test_accelerator_contract.py`. |
| `INFERREF_REQUIRE_XPU_MODELS` | Set to `1` to fail instead of skipping XPU Hugging Face model tests in `tests/frontend/test_xpu_transformers.py`. |
| `INFERREF_MODEL_DIR` | Default local checkpoint directory for `examples/quantization/qualify_whole_model_generation.py --model`. |
| `INFERREF_MLX_MODEL_DIR` | Local MLX checkpoint directory for `tests/mlx/test_frontend_mlx_integration.py`. |
| `INFERREF_QWEN35_MODEL` | Local Qwen3.5 0.8B checkpoint directory for `tests/frontend/test_qwen35_08b.py`. |
| `INFERREF_RUNNER_ROOT` | Custom root directory for `scripts/provision-xpu-runner.ps1` (see `docs/dev/xpu-runner.md`). |
| `INFERREF_XPU_PYTHON` | Python executable path for the self-hosted XPU workflow (see `docs/xpu-sycl.md`). |

Test-only fixture harnesses in `tests/core/` and `tests/fixtures/adapters/`
also use `INFERREF_ENGINE_MODE` (`error`/`mismatch`) and
`INFERREF_ENGINE_STATE_CORRUPTION` (`shape`/`dtype`/`value`/`missing-state`) to
inject controlled adapter failures without external engines.

## Pull requests and contracts

- Add a regression that fails before the fix. User-facing CLI changes need a real
  happy-path invocation and JSON/exit-code assertions, not only mocked dispatch.
- Keep the core importable without Torch. Preserve filesystem containment and
  treat adapters/plugins as executable trusted configuration.
- Do not renumber dtype wire codes or silently change report fields. Document
  compatibility changes and bump the affected artifact schema when necessary.
- Add user-visible changes to `CHANGELOG.md` under Unreleased. Keep unrelated
  refactors and generated traces/build products out of the patch.
- Historical status reports are dated evidence, not the current user manual.

## Extension authors

See [detectors and extensions](docs/EXTENDING.md),
[semantic plugins](docs/semantic-plugins.md), and the
[comparator protocol](docs/spec/InferRef_0.9_Semantic_Validation.md).
Comparator distributions register entry points in `inferref.comparators`; the
entry-point name must match the plugin's comparator ID. Test discovery, config
validation, passing/mismatching artifacts, and plugin exceptions in an isolated
environment. `inferref comparator list --json` inspects discovery; custom
comparators operate on testcase output roles, not full trace pairs.

The package ships `py.typed` so type checkers can consume existing inline hints;
this is not a claim that every public API is fully statically typed.
