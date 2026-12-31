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
