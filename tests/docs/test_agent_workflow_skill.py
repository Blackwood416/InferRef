"""A4 validation harness for the agent workflow guide and Codex skill.

Runs in tests/core style: no PyTorch and no MCP package are imported by the
checked paths. The harness itself is stdlib-only.
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib.util
import io
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "check_agent_workflow_skill.py"


@dataclasses.dataclass(frozen=True)
class _RunResult:
    returncode: int
    stdout: str
    stderr: str


def _load_checker_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_agent_workflow_skill", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_CHECKER = _load_checker_module()

MINIMAL_SKILL = """---
name: inferref
description: "validate inference engines"
---
# InferRef

Use `inferref doctor --json`.
"""

MINIMAL_GUIDE = """# Workflow guide

```powershell
inferref doctor --json
```
"""


@pytest.fixture(scope="module")
def cli_metadata() -> object:
    return _CHECKER.load_cli_metadata(REPO_ROOT)


def _run(repo: Path, metadata: object) -> _RunResult:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        returncode = _CHECKER.main(["--repo", str(repo)], metadata=metadata)
    return _RunResult(
        returncode=returncode,
        stdout=stdout.getvalue(),
        stderr=stderr.getvalue(),
    )


def _tree(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "docs").mkdir(parents=True)
    (repo / "skills" / "inferref" / "references").mkdir(parents=True)
    return repo


def _write(repo: Path, relative: str, content: str) -> None:
    path = repo / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_check_passes_on_current_repo(cli_metadata: object) -> None:
    result = _run(REPO_ROOT, cli_metadata)
    assert result.returncode == 0, result.stderr
    assert "OK: agent workflow checks passed" in result.stdout


def test_check_fails_when_guide_is_missing(
    tmp_path: Path, cli_metadata: object
) -> None:
    repo = _tree(tmp_path)
    _write(repo, "skills/inferref/SKILL.md", MINIMAL_SKILL)
    result = _run(repo, cli_metadata)
    assert result.returncode == 1
    assert "docs/AGENT_WORKFLOW.md" in result.stderr


def test_check_fails_on_unknown_command(
    tmp_path: Path, cli_metadata: object
) -> None:
    repo = _tree(tmp_path)
    _write(repo, "docs/AGENT_WORKFLOW.md", MINIMAL_GUIDE)
    _write(repo, "skills/inferref/SKILL.md", MINIMAL_SKILL)
    _write(
        repo,
        "docs/AGENT_WORKFLOW.md",
        "```powershell\ninferref frobnicate --json\n```\n",
    )
    result = _run(repo, cli_metadata)
    assert result.returncode == 1
    assert "unknown CLI command: inferref frobnicate" in result.stderr


def test_check_fails_on_unknown_flag(tmp_path: Path, cli_metadata: object) -> None:
    repo = _tree(tmp_path)
    _write(repo, "skills/inferref/SKILL.md", MINIMAL_SKILL)
    _write(
        repo,
        "docs/AGENT_WORKFLOW.md",
        "```powershell\ninferref doctor --bogus-flag --json\n```\n",
    )
    result = _run(repo, cli_metadata)
    assert result.returncode == 1
    assert "unknown flag '--bogus-flag' for inferref doctor" in result.stderr


def test_check_fails_on_bad_frontmatter(
    tmp_path: Path, cli_metadata: object
) -> None:
    repo = _tree(tmp_path)
    _write(repo, "docs/AGENT_WORKFLOW.md", MINIMAL_GUIDE)
    _write(
        repo,
        "skills/inferref/SKILL.md",
        "---\nname: wrong-name\ndescription: \"x\"\n---\n# InferRef\n",
    )
    result = _run(repo, cli_metadata)
    assert result.returncode == 1
    assert "name must be 'inferref'" in result.stderr


def test_check_fails_on_missing_reference_file(
    tmp_path: Path, cli_metadata: object
) -> None:
    repo = _tree(tmp_path)
    _write(repo, "docs/AGENT_WORKFLOW.md", MINIMAL_GUIDE)
    _write(
        repo,
        "skills/inferref/SKILL.md",
        MINIMAL_SKILL
        + "\n| [references/cli.md](references/cli.md) | exact CLI commands |\n",
    )
    result = _run(repo, cli_metadata)
    assert result.returncode == 1
    assert "referenced file does not exist: references/cli.md" in result.stderr


def test_check_fails_on_author_machine_path(
    tmp_path: Path, cli_metadata: object
) -> None:
    repo = _tree(tmp_path)
    _write(repo, "skills/inferref/SKILL.md", MINIMAL_SKILL)
    _write(
        repo,
        "docs/AGENT_WORKFLOW.md",
        MINIMAL_GUIDE + "\n```text\nE:\\RiderProjects\\private\n```\n",
    )
    result = _run(repo, cli_metadata)
    assert result.returncode == 1
    assert "author machine path" in result.stderr


def test_check_fails_on_credential_like_value(
    tmp_path: Path, cli_metadata: object
) -> None:
    repo = _tree(tmp_path)
    _write(repo, "skills/inferref/SKILL.md", MINIMAL_SKILL)
    _write(
        repo,
        "docs/AGENT_WORKFLOW.md",
        MINIMAL_GUIDE + "\n```text\napi_key = sk-abcdefghijklmnopqrstuvwx\n```\n",
    )
    result = _run(repo, cli_metadata)
    assert result.returncode == 1
    assert "credential-like value" in result.stderr


def test_script_runs_without_site_packages() -> None:
    """The harness itself must stay stdlib-only (-S disables site-packages)."""

    result = subprocess.run(
        [sys.executable, "-S", str(SCRIPT), "--repo", str(REPO_ROOT)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "OK: agent workflow checks passed" in result.stdout


def _valid_repo(tmp_path: Path, guide: str) -> Path:
    repo = _tree(tmp_path)
    _write(repo, "docs/AGENT_WORKFLOW.md", guide)
    _write(repo, "skills/inferref/SKILL.md", MINIMAL_SKILL)
    _write(repo, "skills/inferref/agents/openai.yaml", "name: inferref\n")
    return repo


@pytest.mark.parametrize(
    ("command", "expected_error"),
    [
        (
            "inferref adapter bogus_subcmd",
            "unknown CLI subcommand: inferref adapter bogus_subcmd",
        ),
        (
            "inferref alignment bogus_subcmd",
            "unknown CLI subcommand: inferref alignment bogus_subcmd",
        ),
        (
            "inferref agent align bogus_subcmd",
            "unknown CLI subcommand: inferref agent align bogus_subcmd",
        ),
        (
            "inferref agent alignment bogus_subcmd",
            "unknown CLI subcommand: inferref agent alignment bogus_subcmd",
        ),
    ],
)
def test_check_rejects_bogus_nested_subcommands(
    tmp_path: Path,
    cli_metadata: object,
    command: str,
    expected_error: str,
) -> None:
    repo = _valid_repo(tmp_path, f"```bash\n{command}\n```\n")
    result = _run(repo, cli_metadata)
    assert result.returncode == 1
    assert expected_error in result.stderr


def test_check_accepts_valid_recursive_commands_and_group_help(
    tmp_path: Path, cli_metadata: object
) -> None:
    guide = """# Workflow guide

```bash
inferref adapter --help
inferref adapter scaffold testcase/ --language cpp -o adapter/ --runtime-bridge --json
inferref alignment init trace/ adapter.json --dir alignment/ --json
inferref agent align init trace/ adapter.json --dir alignment/ --json
inferref agent alignment status alignment/ --json
inferref export trace/ -o trace.json
inferref export trace/ --json
inferref align note session boundary category text --author tester --json
```
"""
    repo = _valid_repo(tmp_path, guide)
    result = _run(repo, cli_metadata)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("command", "expected_error"),
    [
        (
            "inferref adapter scaffold testcase/ --bogus-flag",
            "unknown flag '--bogus-flag' for inferref adapter scaffold",
        ),
        (
            "inferref agent align init trace/ adapter.json --bogus-flag",
            "unknown flag '--bogus-flag' for inferref agent align init",
        ),
        (
            "inferref export trace/ --bogus-flag",
            "unknown flag '--bogus-flag' for inferref export",
        ),
        (
            "inferref adapter --bogus-flag",
            "unknown flag '--bogus-flag' for inferref adapter",
        ),
    ],
)
def test_check_rejects_unknown_flags_for_recursive_commands(
    tmp_path: Path,
    cli_metadata: object,
    command: str,
    expected_error: str,
) -> None:
    repo = _valid_repo(tmp_path, f"```bash\n{command}\n```\n")
    result = _run(repo, cli_metadata)
    assert result.returncode == 1
    assert expected_error in result.stderr


def test_check_does_not_bleed_flags_across_non_continuation_lines(
    tmp_path: Path, cli_metadata: object
) -> None:
    guide = """# Workflow guide

```bash
inferref doctor --json
python examples/engine_sim/rope_numpy.py repro/rope --output engine-bad/ --inject-bug
```
"""
    repo = _valid_repo(tmp_path, guide)
    result = _run(repo, cli_metadata)
    assert result.returncode == 0, result.stderr


def test_check_scopes_shell_continuations_for_bash_and_powershell(
    tmp_path: Path, cli_metadata: object
) -> None:
    valid_guide = """# Workflow guide

```bash
inferref adapter scaffold testcase/ \\
  --language cpp \\
  --runtime-bridge --json
python helper.py --unrelated-flag
```

```powershell
inferref agent align init trace/ adapter.json `
  --dir alignment/ `
  --json
python helper.py --another-unrelated-flag
```
"""
    repo = _valid_repo(tmp_path / "valid", valid_guide)
    result = _run(repo, cli_metadata)
    assert result.returncode == 0, result.stderr

    invalid_guide = """# Workflow guide

```powershell
inferref adapter scaffold testcase/ `
  --bogus-continuation-flag
```
"""
    bad_repo = _valid_repo(tmp_path / "invalid", invalid_guide)
    bad_result = _run(bad_repo, cli_metadata)
    assert bad_result.returncode == 1
    assert (
        "unknown flag '--bogus-continuation-flag' for inferref adapter scaffold"
        in bad_result.stderr
    )


def test_load_cli_metadata_fails_loudly_on_nonzero_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=["python", "-c", "..."],
            returncode=2,
            stdout="",
            stderr="ModuleNotFoundError: No module named 'numpy'\n",
        )

    monkeypatch.setattr(_CHECKER.subprocess, "run", _fake_run)
    with pytest.raises(_CHECKER.MetadataProbeError) as exc_info:
        _CHECKER.load_cli_metadata(REPO_ROOT)
    assert "exit code 2" in str(exc_info.value)
    assert "No module named 'numpy'" in str(exc_info.value)


def test_load_cli_metadata_fails_loudly_on_invalid_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=["python", "-c", "..."],
            returncode=0,
            stdout="{not-valid-json",
            stderr="warning: partial output\n",
        )

    monkeypatch.setattr(_CHECKER.subprocess, "run", _fake_run)
    with pytest.raises(_CHECKER.MetadataProbeError) as exc_info:
        _CHECKER.load_cli_metadata(REPO_ROOT)
    assert "invalid JSON" in str(exc_info.value)
    assert "warning: partial output" in str(exc_info.value)


def test_main_exits_nonzero_with_stderr_when_probe_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _valid_repo(tmp_path, MINIMAL_GUIDE)

    def _boom(repo_root: Path = REPO_ROOT) -> object:
        raise _CHECKER.MetadataProbeError("CLI metadata probe failed: simulated error")

    monkeypatch.setattr(_CHECKER, "load_cli_metadata", _boom)
    result = _run(repo, metadata=None)
    assert result.returncode == 1
    assert "CLI metadata probe failed: simulated error" in result.stderr


def test_check_rejects_escaping_relative_links_in_references_and_skill(
    tmp_path: Path, cli_metadata: object
) -> None:
    repo = _valid_repo(tmp_path, MINIMAL_GUIDE)
    # Target exists in the outer repo, but escapes skills/inferref/.
    _write(repo, "docs/EXTENDING.md", "# Extending\n")
    _write(
        repo,
        "skills/inferref/references/workflows.md",
        "# Workflows\n\n- [EXTENDING](../../../docs/EXTENDING.md)\n",
    )
    _write(
        repo,
        "skills/inferref/SKILL.md",
        MINIMAL_SKILL + "\n- [EXTENDING](../../docs/EXTENDING.md)\n",
    )
    result = _run(repo, cli_metadata)
    assert result.returncode == 1
    assert (
        "skills/inferref/references/workflows.md: relative link escapes "
        "skills/inferref: ../../../docs/EXTENDING.md"
    ) in result.stderr
    assert (
        "skills/inferref/SKILL.md: relative link escapes "
        "skills/inferref: ../../docs/EXTENDING.md"
    ) in result.stderr


def test_check_validates_missing_and_valid_links_in_references(
    tmp_path: Path, cli_metadata: object
) -> None:
    valid_repo = _valid_repo(tmp_path / "valid", MINIMAL_GUIDE)
    _write(valid_repo, "skills/inferref/references/cli.md", "# CLI\n")
    _write(
        valid_repo,
        "skills/inferref/references/workflows.md",
        "# Workflows\n\n"
        "- [CLI](cli.md#mcp-tools)\n"
        "- [Skill](../SKILL.md)\n"
        "- [Repo](https://github.com/Blackwood416/InferRef)\n",
    )
    valid_result = _run(valid_repo, cli_metadata)
    assert valid_result.returncode == 0, valid_result.stderr

    broken_repo = _valid_repo(tmp_path / "broken", MINIMAL_GUIDE)
    _write(
        broken_repo,
        "skills/inferref/references/workflows.md",
        "# Workflows\n\n- [Missing](does_not_exist.md)\n",
    )
    broken_result = _run(broken_repo, cli_metadata)
    assert broken_result.returncode == 1
    assert (
        "skills/inferref/references/workflows.md: referenced file does not exist: "
        "does_not_exist.md"
    ) in broken_result.stderr


def test_load_mcp_tool_params_parses_all_server_tools_without_importing_mcp() -> None:
    tool_params = _CHECKER.load_mcp_tool_params(REPO_ROOT)
    assert len(tool_params) == 15
    for tool_name in (
        "inferref_compare_outputs",
        "inferref_run_engine",
        "inferref_run_scenario",
    ):
        assert {"comparator", "comparison_config"} <= tool_params[tool_name]


def test_check_detects_missing_and_unknown_mcp_parameters_in_cli_ref(
    tmp_path: Path, cli_metadata: object
) -> None:
    missing_repo = _valid_repo(tmp_path / "missing", MINIMAL_GUIDE)
    _write(
        missing_repo,
        "skills/inferref/references/cli.md",
        "# CLI\n\n"
        "- `inferref_compare_outputs(testcase, engine_output, atol, rtol, "
        "ignore_stride, strict_layout, first_failure)`.\n",
    )
    missing_result = _run(missing_repo, cli_metadata)
    assert missing_result.returncode == 1
    assert (
        "missing MCP parameter 'comparator' for inferref_compare_outputs"
        in missing_result.stderr
    )
    assert (
        "missing MCP parameter 'comparison_config' for inferref_compare_outputs"
        in missing_result.stderr
    )

    unknown_repo = _valid_repo(tmp_path / "unknown", MINIMAL_GUIDE)
    _write(
        unknown_repo,
        "skills/inferref/references/cli.md",
        "# CLI\n\n"
        "- `inferref_verify_patch(session, rebuild, include_neighbors, bogus_arg)`.\n",
    )
    unknown_result = _run(unknown_repo, cli_metadata)
    assert unknown_result.returncode == 1
    assert (
        "unknown MCP parameter 'bogus_arg' for inferref_verify_patch"
        in unknown_result.stderr
    )


def test_check_accepts_shorthand_mcp_parameters_in_cli_ref(
    tmp_path: Path, cli_metadata: object
) -> None:
    repo = _valid_repo(tmp_path, MINIMAL_GUIDE)
    _write(
        repo,
        "skills/inferref/references/cli.md",
        "# CLI\n\n"
        "- `inferref_capabilities()`\n"
        "- `inferref_extract_testcase(trace, output, region|op_id, name, "
        "input_names, output_names, contracts)`.\n",
    )
    result = _run(repo, cli_metadata)
    assert result.returncode == 0, result.stderr


def test_main_passes_resolved_repo_to_load_cli_metadata(
    tmp_path: Path,
    cli_metadata: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _valid_repo(tmp_path, MINIMAL_GUIDE)
    probed: list[Path] = []

    def _fake_load_cli_metadata(repo_root: Path = REPO_ROOT) -> object:
        probed.append(repo_root)
        return cli_metadata

    monkeypatch.setattr(_CHECKER, "load_cli_metadata", _fake_load_cli_metadata)
    result = _run(repo, metadata=None)
    assert result.returncode == 0, result.stderr
    assert probed == [repo.resolve()]


def test_cleanliness_errors_format_paths_relative_to_repo(
    tmp_path: Path, cli_metadata: object
) -> None:
    repo = _valid_repo(
        tmp_path,
        MINIMAL_GUIDE
        + "\n```text\nE:\\RiderProjects\\private\napi_key = sk-abcdefghijklmnopqrstuvwx\n```\n",
    )
    result = _run(repo, cli_metadata)
    assert result.returncode == 1
    assert (
        "ERROR: docs/AGENT_WORKFLOW.md: contains author machine path:"
        in result.stderr
    )
    assert (
        "ERROR: docs/AGENT_WORKFLOW.md: contains credential-like value:"
        in result.stderr
    )
    assert str(repo) not in result.stderr


def test_check_ignores_script_flags_after_double_dash(
    tmp_path: Path, cli_metadata: object
) -> None:
    repo = _valid_repo(
        tmp_path / "pass",
        "```powershell\n"
        "inferref trace examples/mini_llama/run_trace.py -o trace/ "
        "--capture-tensors all --json -- --no-trace\n"
        "```\n",
    )
    result = _run(repo, cli_metadata)
    assert result.returncode == 0, result.stderr

    bad_repo = _valid_repo(
        tmp_path / "fail",
        "```powershell\n"
        "inferref trace examples/mini_llama/run_trace.py -o trace/ "
        "--bogus-flag -- --no-trace\n"
        "```\n",
    )
    bad_result = _run(bad_repo, cli_metadata)
    assert bad_result.returncode == 1
    assert "unknown flag '--bogus-flag' for inferref trace" in bad_result.stderr
