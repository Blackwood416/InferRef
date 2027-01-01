"""Regression checks for README/CONTRIBUTING drift, release gates, and repo hygiene."""

from __future__ import annotations

import argparse
import ast
import itertools
import math
import re
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from inferref.cli.main import build_parser

REPO_ROOT = Path(__file__).resolve().parents[2]
README_PATH = REPO_ROOT / "README.md"
CONTRIBUTING_PATH = REPO_ROOT / "CONTRIBUTING.md"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
CIRCLECI_CONFIG_PATH = REPO_ROOT / ".circleci" / "config.yml"
NIGHTLY_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "nightly.yml"
PACKAGE_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "package.yml"
XPU_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "xpu.yml"
GITIGNORE_PATH = REPO_ROOT / ".gitignore"
DISTRIBUTION_DOC_PATH = REPO_ROOT / "docs" / "DISTRIBUTION.md"
EXTENDING_DOC_PATH = REPO_ROOT / "docs" / "EXTENDING.md"
BUILD_RELEASE_ASSETS_PATH = REPO_ROOT / "scripts" / "build_release_assets.py"

_AUTHOR_PATH_RE = re.compile(
    r"E:[/\\](?:RiderProjects|InferRefRunner)", re.IGNORECASE
)

_HYGIENE_GLOBS = ("*.py", "*.ps1", "*.sh", "*.md")

# Files that intentionally reference the author-machine path pattern as part of
# negative-test fixtures, specs, or the path-hygiene checker itself.
_ALLOWED_AUTHOR_PATH_FILES = frozenset(
    {
        "docs/spec/InferRef_0.7_Agent_Workflow_Skill.md",
        "scripts/check_agent_workflow_skill.py",
        "tests/docs/test_agent_workflow_skill.py",
        "tests/docs/test_readme_and_hygiene.py",
    }
)

# Historical point-in-time status snapshots are excluded from active path hygiene.
_EXCLUDED_AUTHOR_PATH_PREFIXES = ("docs/dev/status/",)


def _extract_markdown_section(text: str, heading: str) -> str:
    pattern = re.compile(
        rf"^## {re.escape(heading)}\s*$(.*?)(?:^## |\Z)",
        re.MULTILINE | re.DOTALL,
    )
    match = pattern.search(text)
    assert match is not None, f"README.md is missing '## {heading}' section"
    return match.group(1)


def _top_level_cli_subcommands() -> set[str]:
    parser = build_parser()
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return set(action.choices.keys())
    raise AssertionError("build_parser() did not register a top-level subparser")


def _tracked_hygiene_files() -> list[Path]:
    result = subprocess.run(
        ["git", "ls-files", "--", *_HYGIENE_GLOBS],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode == 0:
        return [
            REPO_ROOT / rel
            for rel in result.stdout.splitlines()
            if rel.strip() and (REPO_ROOT / rel).is_file()
        ]
    # Fallback when running outside a git checkout.
    seen: set[Path] = set()
    files: list[Path] = []
    for root_name in ("inferref", "tests", "scripts", "examples", "docs"):
        root_dir = REPO_ROOT / root_name
        if root_dir.is_dir():
            for pattern in _HYGIENE_GLOBS:
                for candidate in sorted(root_dir.rglob(pattern)):
                    if candidate.is_file() and candidate not in seen:
                        seen.add(candidate)
                        files.append(candidate)
    if README_PATH.is_file() and README_PATH not in seen:
        seen.add(README_PATH)
        files.append(README_PATH)
    return files


def _find_author_path_offenders(
    repo_root: Path, files: Iterable[Path]
) -> list[str]:
    offenders: list[str] = []
    for path in files:
        rel = path.relative_to(repo_root).as_posix()
        if rel in _ALLOWED_AUTHOR_PATH_FILES:
            continue
        if any(rel.startswith(prefix) for prefix in _EXCLUDED_AUTHOR_PATH_PREFIXES):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if _AUTHOR_PATH_RE.search(line):
                offenders.append(f"{rel}:{lineno}: {line.strip()}")
    return offenders
def _parse_optional_dependency_names_fallback(toml_text: str) -> set[str]:
    """Extract [project.optional-dependencies] keys without tomllib (Python 3.10)."""
    section_match = re.search(
        r"^\[project\.optional-dependencies\]\s*$(.*?)(?:^\[|\Z)",
        toml_text,
        re.MULTILINE | re.DOTALL,
    )
    assert section_match is not None, (
        "pyproject.toml is missing [project.optional-dependencies]"
    )
    names: set[str] = set()
    bracket_depth = 0
    for raw_line in section_match.group(1).splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if bracket_depth == 0:
            key_match = re.match(r"^([A-Za-z0-9_-]+)\s*=", line)
            if key_match:
                names.add(key_match.group(1))
        bracket_depth += line.count("[") - line.count("]")
    return names


def _pyproject_optional_dependency_names() -> set[str]:
    toml_text = PYPROJECT_PATH.read_text(encoding="utf-8")
    try:
        import tomllib  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        return _parse_optional_dependency_names_fallback(toml_text)
    data = tomllib.loads(toml_text)
    return set(data.get("project", {}).get("optional-dependencies", {}).keys())


def _parse_circleci_ci_workflow_jobs(config_text: str) -> set[str]:
    """Parse job context names from workflows.ci.jobs without requiring PyYAML."""
    lines = config_text.splitlines()
    in_workflows = False
    in_ci = False
    in_jobs = False
    jobs_indent: int | None = None
    entries: list[tuple[str, list[str]]] = []
    current_job: str | None = None
    current_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))

        if not in_workflows:
            if indent == 0 and stripped == "workflows:":
                in_workflows = True
            continue

        if indent == 0:
            break

        if not in_ci:
            if stripped == "ci:":
                in_ci = True
            continue

        if not in_jobs:
            if stripped == "jobs:":
                in_jobs = True
                jobs_indent = indent
            continue

        assert jobs_indent is not None
        if indent <= jobs_indent:
            break

        if indent == jobs_indent + 2 and stripped.startswith("- "):
            if current_job is not None:
                entries.append((current_job, current_lines))
            job_spec = stripped[2:].strip()
            current_job = job_spec.rstrip(":").strip()
            current_lines = []
        elif current_job is not None:
            current_lines.append(line)

    if current_job is not None:
        entries.append((current_job, current_lines))

    resolved: set[str] = set()
    for job_key, body_lines in entries:
        explicit_name: str | None = None
        in_matrix_params = False
        params_indent: int | None = None
        matrix_params: list[list[str]] = []

        for body_line in body_lines:
            body_stripped = body_line.strip()
            body_indent = len(body_line) - len(body_line.lstrip(" "))
            if body_stripped.startswith("name:"):
                explicit_name = body_stripped.split(":", 1)[1].strip().strip("\"'")
            if body_stripped == "parameters:":
                in_matrix_params = True
                params_indent = body_indent
                continue
            if in_matrix_params:
                assert params_indent is not None
                if body_indent <= params_indent:
                    in_matrix_params = False
                else:
                    param_match = re.match(r"^[A-Za-z0-9_-]+:\s*(\[.*\])$", body_stripped)
                    if param_match:
                        values = ast.literal_eval(param_match.group(1))
                        matrix_params.append([str(v) for v in values])

        if explicit_name is not None:
            resolved.add(explicit_name)
        elif matrix_params:
            for combo in itertools.product(*matrix_params):
                resolved.add("-".join([job_key, *combo]))
        else:
            resolved.add(job_key)

    return resolved


def _parse_package_workflow_required_circleci_jobs(workflow_text: str) -> set[str]:
    match = re.search(
        r'required\s*=\s*\{"ci/circleci:\s*"\s*\+\s*name\s+for\s+name\s+in\s*(\([^)]*\))\}',
        workflow_text,
        re.DOTALL,
    )
    assert match is not None, (
        "Could not locate required CircleCI status set in .github/workflows/package.yml"
    )
    names = ast.literal_eval(match.group(1))
    return {str(name) for name in names}


def _parse_skip_directory_names(script_text: str) -> set[str]:
    tree = ast.parse(script_text)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "SKIP_DIRECTORY_NAMES":
                    value = ast.literal_eval(node.value)
                    return {str(item) for item in value}
    raise AssertionError(
        "SKIP_DIRECTORY_NAMES not found in scripts/build_release_assets.py"
    )


def _parse_xpu_root_outputs(workflow_text: str) -> set[str]:
    outputs: set[str] = set()
    for match in re.finditer(r"Tee-Object\s+-FilePath\s+([^\s`]+)", workflow_text):
        outputs.add(match.group(1).strip("\"'"))
    for match in re.finditer(r"--junitxml=([^\s`]+)", workflow_text):
        outputs.add(match.group(1).strip("\"'"))

    upload_match = re.search(
        r"path:[ \t]*\|[ \t]*\n((?:[ \t]+\S+[ \t]*\n?)+)",
        workflow_text,
    )
    if upload_match is not None:
        for line in upload_match.group(1).splitlines():
            entry = line.strip()
            if entry:
                outputs.add(entry)
    return outputs


def _gitignore_entries(gitignore_text: str) -> set[str]:
    entries: set[str] = set()
    for raw_line in gitignore_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        entries.add(line.lstrip("/").rstrip("/"))
    return entries


def test_readme_cli_table_covers_all_top_level_subcommands() -> None:
    readme_text = README_PATH.read_text(encoding="utf-8")
    cli_section = _extract_markdown_section(readme_text, "CLI")
    documented = set(re.findall(r"`inferref\s+([a-z][a-z0-9_-]*)\b", cli_section))
    expected = _top_level_cli_subcommands()
    missing = sorted(expected - documented)
    assert not missing, (
        f"README.md ## CLI section is missing top-level subcommands: {missing}"
    )


def test_readme_install_covers_all_user_facing_optional_extras() -> None:
    readme_text = README_PATH.read_text(encoding="utf-8")
    install_section = _extract_markdown_section(readme_text, "Install")
    documented = set(re.findall(r"inferref\[([A-Za-z0-9_-]+)\]", install_section))
    expected = _pyproject_optional_dependency_names() - {"dev"}
    missing = sorted(expected - documented)
    assert not missing, (
        f"README.md ## Install section is missing pyproject.toml optional extras: {missing}"
    )


def _extract_build_release_asset_invocations(text: str) -> list[str]:
    """Collect full scripts/build_release_assets.py commands across line continuations."""
    invocations: list[str] = []
    lines = text.splitlines()
    idx = 0
    while idx < len(lines):
        if "scripts/build_release_assets.py" in lines[idx]:
            parts = [lines[idx].strip()]
            while parts[-1].endswith(("\\", "`")) and idx + 1 < len(lines):
                parts[-1] = parts[-1][:-1].rstrip()
                idx += 1
                parts.append(lines[idx].strip())
            invocations.append(" ".join(parts))
        idx += 1
    return invocations


def _parse_comparator_entry_points(toml_text: str) -> dict[str, str]:
    """Parse [project.entry-points."inferref.comparators"] with Python 3.10 fallback."""
    try:
        import tomllib  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        section_match = re.search(
            r'^\[project\.entry-points\."inferref\.comparators"\]\s*$(.*?)(?:^\[|\Z)',
            toml_text,
            re.MULTILINE | re.DOTALL,
        )
        assert section_match is not None, (
            'TOML snippet is missing [project.entry-points."inferref.comparators"]'
        )
        entries: dict[str, str] = {}
        for raw_line in section_match.group(1).splitlines():
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            match = re.match(
                r'^(?:"([^"]+)"|\'([^\']+)\'|([A-Za-z0-9_-]+))\s*=\s*"([^"]+)"$',
                line,
            )
            assert match is not None, f"Could not parse TOML entry-point line: {line!r}"
            key = match.group(1) or match.group(2) or match.group(3)
            entries[key] = match.group(4)
        return entries
    data = tomllib.loads(toml_text)
    raw_entries = data.get("project", {}).get("entry-points", {}).get("inferref.comparators", {})
    return {str(k): str(v) for k, v in raw_entries.items()}


def test_docs_match_circleci_lint_and_test_commands() -> None:
    circleci_text = CIRCLECI_CONFIG_PATH.read_text(encoding="utf-8")
    contributing_text = CONTRIBUTING_PATH.read_text(encoding="utf-8")
    pyproject_text = PYPROJECT_PATH.read_text(encoding="utf-8")
    readme_text = README_PATH.read_text(encoding="utf-8")
    readme_tests_section = _extract_markdown_section(readme_text, "Tests")
    readme_engine_section = _extract_markdown_section(
        readme_text, "Engine side (no PyTorch, no Python)"
    )

    ruff_match = re.search(
        r"^\s*(?:command:\s*)?(ruff check [^\n]+)$", circleci_text, re.MULTILINE
    )
    mypy_matches = re.findall(
        r"^\s*(?:command:\s*)?(mypy [^\n]+)$", circleci_text, re.MULTILINE
    )
    mypy_ratchet_match = re.search(
        r"^\s*(?:command:\s*)?(python \.circleci/check_ci\.py mypy-ratchet [^\n]+)$",
        circleci_text,
        re.MULTILINE,
    )
    assert ruff_match is not None, ".circleci/config.yml is missing ruff check command"
    assert mypy_matches, ".circleci/config.yml is missing mypy command"
    assert mypy_ratchet_match is not None, (
        ".circleci/config.yml is missing mypy-ratchet command"
    )

    required_commands = [
        ruff_match.group(1).strip(),
        *(cmd.strip() for cmd in mypy_matches),
        mypy_ratchet_match.group(1).strip(),
        "-DINFERREF_CPP_WERROR=ON",
        "pytest tests/docs",
        'pytest tests/core -m "slow and not cpp"',
        "pytest tests/core tests/agent/test_cpp_lut_benchmark.py -m cpp",
    ]
    for cmd in required_commands:
        assert cmd in circleci_text, f"Expected CI command not found in .circleci/config.yml: {cmd}"
        assert cmd in contributing_text, (
            f"CONTRIBUTING.md is missing CI command: {cmd}"
        )
        assert cmd in readme_tests_section, (
            f"README.md ## Tests section is missing CI command: {cmd}"
        )

    assert "-DINFERREF_CPP_WERROR=ON" in readme_engine_section, (
        "README.md ## Engine side section is missing -DINFERREF_CPP_WERROR=ON"
    )
    assert "benchmark:" in pyproject_text, "pyproject.toml is missing benchmark marker"
    assert "@pytest.mark.benchmark" in contributing_text and "-m benchmark" in contributing_text, (
        "CONTRIBUTING.md must document the @pytest.mark.benchmark marker and -m benchmark invocation"
    )

    assert "uvx ruff" not in contributing_text, (
        "CONTRIBUTING.md must use pinned `uv run --no-sync ruff ...` instead of unpinned `uvx ruff`"
    )


def test_release_asset_commands_use_verify() -> None:
    for path, min_invocations in (
        (PACKAGE_WORKFLOW_PATH, 2),
        (DISTRIBUTION_DOC_PATH, 2),
    ):
        invocations = _extract_build_release_asset_invocations(
            path.read_text(encoding="utf-8")
        )
        assert len(invocations) >= min_invocations, (
            f"Expected at least {min_invocations} scripts/build_release_assets.py "
            f"invocations in {path.relative_to(REPO_ROOT)}, found {len(invocations)}"
        )
        for cmd in invocations:
            assert "--verify" in cmd, (
                f"{path.relative_to(REPO_ROOT)} runs scripts/build_release_assets.py "
                f"without --verify: {cmd}"
            )


def test_extending_comparator_plugin_entry_point_matches_id() -> None:
    extending_text = EXTENDING_DOC_PATH.read_text(encoding="utf-8")
    section = _extract_markdown_section(extending_text, "5. Add a comparator plugin")

    toml_match = re.search(r"```toml\s*\n(.*?)```", section, re.DOTALL)
    py_match = re.search(r"```python\s*\n(.*?)```", section, re.DOTALL)
    assert toml_match is not None, "docs/EXTENDING.md section 5 is missing a TOML example"
    assert py_match is not None, "docs/EXTENDING.md section 5 is missing a Python example"

    entry_points = _parse_comparator_entry_points(toml_match.group(1))
    assert entry_points, "No comparator entry points found in docs/EXTENDING.md"

    tree = ast.parse(py_match.group(1))
    class_ids: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for stmt in node.body:
                if isinstance(stmt, ast.Assign):
                    for target in stmt.targets:
                        if (
                            isinstance(target, ast.Name)
                            and target.id == "id"
                            and isinstance(stmt.value, ast.Constant)
                            and isinstance(stmt.value.value, str)
                        ):
                            class_ids[node.name] = stmt.value.value

    for entry_name, target in entry_points.items():
        class_name = target.rsplit(":", 1)[-1]
        assert class_name in class_ids, (
            f"docs/EXTENDING.md entry point {entry_name!r} references {class_name!r}, "
            "which does not define a string `id` attribute in the Python snippet"
        )
        assert entry_name == class_ids[class_name], (
            f"docs/EXTENDING.md comparator entry point {entry_name!r} does not match "
            f"{class_name}.id ({class_ids[class_name]!r})"
        )


def test_package_workflow_requires_all_circleci_ci_jobs() -> None:
    circleci_jobs = _parse_circleci_ci_workflow_jobs(
        CIRCLECI_CONFIG_PATH.read_text(encoding="utf-8")
    )
    package_required = _parse_package_workflow_required_circleci_jobs(
        PACKAGE_WORKFLOW_PATH.read_text(encoding="utf-8")
    )
    assert circleci_jobs, "Parsed zero jobs from .circleci/config.yml workflows.ci"
    missing = sorted(circleci_jobs - package_required)
    extra = sorted(package_required - circleci_jobs)
    assert not missing and not extra, (
        "Drift between .circleci/config.yml workflows.ci jobs and "
        ".github/workflows/package.yml required CircleCI statuses: "
        f"missing={missing}, extra={extra}"
    )


def test_gitignore_and_release_assets_cover_caches_and_xpu_outputs() -> None:
    expected_caches = {".mypy_cache", ".pytest_cache", ".ruff_cache"}
    skip_dirs = _parse_skip_directory_names(
        BUILD_RELEASE_ASSETS_PATH.read_text(encoding="utf-8")
    )
    missing_skip = sorted(expected_caches - skip_dirs)
    assert not missing_skip, (
        f"scripts/build_release_assets.py SKIP_DIRECTORY_NAMES is missing: {missing_skip}"
    )

    gitignore_entries = _gitignore_entries(GITIGNORE_PATH.read_text(encoding="utf-8"))
    missing_cache_ignores = sorted(expected_caches - gitignore_entries)
    assert not missing_cache_ignores, (
        f".gitignore is missing cache directories: {missing_cache_ignores}"
    )

    xpu_outputs = _parse_xpu_root_outputs(XPU_WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert xpu_outputs, "Parsed zero root outputs from .github/workflows/xpu.yml"
    normalized_xpu_outputs = {item.rstrip("/") for item in xpu_outputs}
    missing_xpu_ignores = sorted(normalized_xpu_outputs - gitignore_entries)
    assert not missing_xpu_ignores, (
        f".gitignore is missing root outputs written by .github/workflows/xpu.yml: {missing_xpu_ignores}"
    )

    if (REPO_ROOT / ".git").exists():
        check_paths = sorted(expected_caches | normalized_xpu_outputs)
        result = subprocess.run(
            ["git", "check-ignore", *check_paths],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, (
            f"git check-ignore failed for {check_paths}: stdout={result.stdout!r} stderr={result.stderr!r}"
        )


def test_pyproject_classifiers_cover_supported_python_minors() -> None:
    pyproject_text = PYPROJECT_PATH.read_text(encoding="utf-8")
    classifiers_match = re.search(
        r"^classifiers\s*=\s*\[(.*?)\]",
        pyproject_text,
        re.MULTILINE | re.DOTALL,
    )
    assert classifiers_match is not None, (
        "pyproject.toml is missing [project].classifiers"
    )
    classifiers = set(re.findall(r'"([^"]+)"', classifiers_match.group(1)))
    expected = {
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
    }
    missing = sorted(expected - classifiers)
    assert not missing, f"pyproject.toml classifiers are missing: {missing}"


def test_cpp_windows_job_runs_install_and_consumer_smoke_tests() -> None:
    config_text = CIRCLECI_CONFIG_PATH.read_text(encoding="utf-8")
    linux_match = re.search(
        r"^  cpp-linux:\s*$(.*?)(?=^  [A-Za-z0-9_-]+:|^\S|\Z)",
        config_text,
        re.MULTILINE | re.DOTALL,
    )
    assert linux_match is not None, ".circleci/config.yml is missing the cpp-linux job"
    linux_text = linux_match.group(1)
    linux_markers = [
        "c++17 c++20",
        "--install cpp/build --prefix",
        "find_package(inferref_cpp ${EXPECTED_VERSION} CONFIG REQUIRED)",
        'add_subdirectory("${INFERREF_CPP_SOURCE_DIR}" inferref_cpp)',
        "target_link_libraries(consumer PRIVATE inferref::headers)",
    ]
    for marker in linux_markers:
        assert marker in linux_text, (
            f"cpp-linux job is missing C++ parity marker: {marker}"
        )

    job_match = re.search(
        r"^  cpp-windows:\s*$(.*?)(?=^\S|\Z)",
        config_text,
        re.MULTILINE | re.DOTALL,
    )
    assert job_match is not None, ".circleci/config.yml is missing the cpp-windows job"
    job_text = job_match.group(1)
    required_markers = [
        "/std:c++17",
        "/std:c++20",
        "/W4 /WX",
        "-ne 16",
        "--install cpp/build --prefix",
        "find_package(inferref_cpp $ExpectedVersion CONFIG REQUIRED)",
        'add_subdirectory("${INFERREF_CPP_SOURCE_DIR}" inferref_cpp)',
        "target_link_libraries(consumer PRIVATE inferref::headers)",
    ]
    for marker in required_markers:
        assert marker in job_text, (
            f"cpp-windows job is missing C++ parity marker: {marker}"
        )


def test_gitignore_covers_scratch_and_cpp_build_directories() -> None:
    gitignore_entries = _gitignore_entries(GITIGNORE_PATH.read_text(encoding="utf-8"))
    assert ".scratch" in gitignore_entries, ".gitignore must ignore .scratch/"
    assert "cpp/build*" in gitignore_entries, (
        ".gitignore must ignore cpp/build*/ so every C++ build tree is excluded"
    )

    if (REPO_ROOT / ".git").exists():
        # Trailing slashes make git treat the non-existent scratch build paths
        # as directories, matching how CMake creates them.
        check_paths = [
            ".scratch/foo",
            "cpp/build/",
            "cpp/build-asan/",
            "cpp/build-any/",
        ]
        result = subprocess.run(
            ["git", "check-ignore", *check_paths],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, (
            f"git check-ignore failed for {check_paths}: "
            f"stdout={result.stdout!r} stderr={result.stderr!r}"
        )
        ignored = set(result.stdout.splitlines())
        missing = sorted(set(check_paths) - ignored)
        assert not missing, f".gitignore does not ignore: {missing}"


def test_tracked_files_have_no_hardcoded_author_paths() -> None:
    offenders = _find_author_path_offenders(REPO_ROOT, _tracked_hygiene_files())
    assert not offenders, (
        "Hardcoded author machine path found in tracked files:\n"
        + "\n".join(offenders)
    )


def test_author_path_hygiene_flags_scripts_and_active_docs(tmp_path: Path) -> None:
    files = {
        "scripts/provision.ps1": "$Root = 'E:\\InferRefRunner'\n",
        "scripts/run.sh": "PYTHON=E:/RiderProjects/InferRef/.venv/bin/python\n",
        "docs/guide.md": "Use `E:/InferRefRunner/xpu-env/Scripts/python.exe`.\n",
        "docs/spec/sample.md": "Run `E:\\RiderProjects\\InferRef\\tool.py`.\n",
        "docs/dev/status/2026-01-01-history.md": "Historical log: E:\\InferRefRunner\n",
        "docs/spec/InferRef_0.7_Agent_Workflow_Skill.md": "Forbidden example: E:\\RiderProjects\n",
        "README.md": "Example workspace: E:/trusted/workspace\n",
    }
    created: list[Path] = []
    for rel, content in files.items():
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        created.append(target)

    offenders = _find_author_path_offenders(tmp_path, created)
    offending_files = {entry.split(":", 1)[0] for entry in offenders}
    assert offending_files == {
        "scripts/provision.ps1",
        "scripts/run.sh",
        "docs/guide.md",
        "docs/spec/sample.md",
    }


@dataclass(frozen=True)
class _JunitGate:
    source: str
    line: int
    report: str
    min_tests: int
    max_skips: int | None
    max_skips_raw: str
    label: str


_JUNIT_INVOCATION_RE = re.compile(
    r"\.circleci/check_ci\.py\s+junit-results\s+(?P<report>\S+)\s+(?P<rest>.+)$"
)
_MIN_TESTS_ARG_RE = re.compile(r"--min-tests\s+(?P<value>\d+)\b")
_MAX_SKIPS_ARG_RE = re.compile(r"--max-skips\s+(?P<value><<[^>]+>>|\d+)")
_LABEL_ARG_RE = re.compile(
    r"""--label\s+(?:"(?P<dq>[^"]+)"|'(?P<sq>[^']+)'|(?P<bare>\S+))"""
)
_PYTEST_COLLECTED_RE = re.compile(
    r"^\s*(?P<collected>\d+)(?:/\d+)?\s+(?:tests?\s+)?collected\b"
)


def _parse_junit_result_gates(config_text: str, *, source: str) -> list[_JunitGate]:
    """Parse every ``.circleci/check_ci.py junit-results`` invocation from a CI file."""
    gates: list[_JunitGate] = []
    lines = config_text.splitlines()
    idx = 0
    while idx < len(lines):
        if ".circleci/check_ci.py junit-results" in lines[idx]:
            start_line = idx + 1
            parts = [lines[idx].strip()]
            while parts[-1].endswith(("\\", "`")) and idx + 1 < len(lines):
                parts[-1] = parts[-1][:-1].rstrip()
                idx += 1
                parts.append(lines[idx].strip())
            command = " ".join(parts)
            inv_match = _JUNIT_INVOCATION_RE.search(command)
            assert inv_match is not None, (
                f"{source}:{start_line}: could not parse junit-results invocation: {command!r}"
            )
            report = inv_match.group("report").strip("\"'")
            rest = inv_match.group("rest")

            min_match = _MIN_TESTS_ARG_RE.search(rest)
            max_match = _MAX_SKIPS_ARG_RE.search(rest)
            label_match = _LABEL_ARG_RE.search(rest)
            assert min_match is not None, (
                f"{source}:{start_line}: missing --min-tests in junit-results invocation: {command!r}"
            )
            assert max_match is not None, (
                f"{source}:{start_line}: missing --max-skips in junit-results invocation: {command!r}"
            )
            assert label_match is not None, (
                f"{source}:{start_line}: missing --label in junit-results invocation: {command!r}"
            )

            max_skips_raw = max_match.group("value")
            max_skips = int(max_skips_raw) if max_skips_raw.isdigit() else None
            label = (
                label_match.group("dq")
                or label_match.group("sq")
                or label_match.group("bare")
                or ""
            )
            gates.append(
                _JunitGate(
                    source=source,
                    line=start_line,
                    report=report,
                    min_tests=int(min_match.group("value")),
                    max_skips=max_skips,
                    max_skips_raw=max_skips_raw,
                    label=label,
                )
            )
        idx += 1
    return gates


def _collect_pytest_count(suite_path: str) -> int:
    """Collect a framework-neutral pytest suite via ``--collect-only -q``."""
    result = subprocess.run(
        [sys.executable, "-m", "pytest", suite_path, "--collect-only", "-q"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, (
        f"pytest --collect-only failed for {suite_path} (exit {result.returncode}):\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    for line in reversed(result.stdout.splitlines()):
        match = _PYTEST_COLLECTED_RE.match(line)
        if match is not None:
            return int(match.group("collected"))
    raise AssertionError(
        f"Could not parse collected test count from pytest output for {suite_path}:\n"
        f"{result.stdout}"
    )


def _format_gate_floors(gates: Iterable[_JunitGate]) -> str:
    return ", ".join(f"{g.label}={g.min_tests}" for g in gates)


def _validate_junit_floor_parity(
    circleci_gates: list[_JunitGate],
    nightly_gates: list[_JunitGate],
) -> list[str]:
    """Check Linux/Windows and CircleCI/nightly --min-tests floor parity."""
    errors: list[str] = []

    ci_core = [g for g in circleci_gates if g.report == "test-results/core/results.xml"]
    linux_core = [g for g in ci_core if "linux" in g.label]
    windows_core = [g for g in ci_core if "windows" in g.label]
    unclassified_core = [g for g in ci_core if g not in linux_core and g not in windows_core]
    if unclassified_core:
        errors.append(
            "Unclassified CircleCI tests/core gates (expected linux or windows in label): "
            + _format_gate_floors(unclassified_core)
        )

    if not linux_core:
        errors.append("No Linux tests/core junit-results gates found in CircleCI config")
    elif len({g.min_tests for g in linux_core}) > 1:
        errors.append(
            "CircleCI Linux tests/core --min-tests floors disagree: "
            + _format_gate_floors(linux_core)
        )

    if not windows_core:
        errors.append("No Windows tests/core junit-results gates found in CircleCI config")
    elif len({g.min_tests for g in windows_core}) > 1:
        errors.append(
            "CircleCI Windows tests/core --min-tests floors disagree: "
            + _format_gate_floors(windows_core)
        )

    if linux_core and windows_core:
        max_linux = max(g.min_tests for g in linux_core)
        inverted = [g for g in windows_core if g.min_tests < max_linux]
        if inverted:
            errors.append(
                "Windows tests/core --min-tests floor is lower than Linux "
                "(Windows executes 1 more core test than Linux): "
                f"windows=[{_format_gate_floors(windows_core)}] vs "
                f"linux=[{_format_gate_floors(linux_core)}]"
            )

    nightly_core = [g for g in nightly_gates if g.report == "test-results/core/results.xml"]
    if not nightly_core:
        errors.append("No tests/core junit-results gate found in nightly.yml")
    elif linux_core:
        linux_floors = {g.min_tests for g in linux_core}
        if len(linux_floors) == 1:
            expected_core = next(iter(linux_floors))
            mismatched_nightly_core = [
                g for g in nightly_core if g.min_tests != expected_core
            ]
            if mismatched_nightly_core:
                errors.append(
                    "nightly.yml tests/core --min-tests disagrees with CircleCI Linux core: "
                    f"nightly=[{_format_gate_floors(nightly_core)}] vs "
                    f"circleci=[{_format_gate_floors(linux_core)}]"
                )

    ci_frontend = [
        g for g in circleci_gates if g.report == "test-results/frontend/results.xml"
    ]
    nightly_frontend = [
        g for g in nightly_gates if g.report == "test-results/frontend/results.xml"
    ]
    if not ci_frontend:
        errors.append("No tests/frontend junit-results gates found in CircleCI config")
    if not nightly_frontend:
        errors.append("No tests/frontend junit-results gate found in nightly.yml")
    all_frontend = [*ci_frontend, *nightly_frontend]
    if all_frontend and len({g.min_tests for g in all_frontend}) > 1:
        errors.append(
            "tests/frontend --min-tests floors disagree across CircleCI and nightly.yml: "
            + _format_gate_floors(all_frontend)
        )

    for report_path, suite_name in (
        ("test-results/docs/results.xml", "tests/docs"),
        ("test-results/mlx/results.xml", "tests/mlx"),
        ("test-results/agent/results.xml", "tests/agent"),
    ):
        suite_gates = [g for g in circleci_gates if g.report == report_path]
        if len(suite_gates) > 1 and len({g.min_tests for g in suite_gates}) > 1:
            errors.append(
                f"CircleCI {suite_name} --min-tests floors disagree: "
                + _format_gate_floors(suite_gates)
            )

    return errors


def _validate_junit_floor_bounds(
    gates: list[_JunitGate],
    *,
    collected: int,
    max_slack_ratio: float,
) -> list[str]:
    """Verify each gate floor is <= executable tests and within the allowed slack band."""
    errors: list[str] = []
    for gate in gates:
        if gate.max_skips is None:
            errors.append(
                f"{gate.label} ({gate.source}:{gate.line}): non-integer --max-skips "
                f"{gate.max_skips_raw!r} cannot be bounds-checked"
            )
            continue

        executable = collected - gate.max_skips
        if executable <= 0:
            errors.append(
                f"{gate.label} ({gate.source}:{gate.line}): executable test count "
                f"{executable} (collected={collected}, max_skips={gate.max_skips}) must be positive"
            )
            continue

        suggested = min(
            executable,
            max(1, math.ceil(executable * (1.0 - max_slack_ratio / 2.0))),
        )
        if gate.min_tests > executable:
            errors.append(
                f"{gate.label} ({gate.source}:{gate.line}): unsafe --min-tests {gate.min_tests} "
                f"exceeds executable tests {executable} "
                f"(collected={collected}, max_skips={gate.max_skips}; "
                f"suggested new floor: {suggested})"
            )
            continue

        slack_ratio = (executable - gate.min_tests) / executable
        if slack_ratio > max_slack_ratio:
            errors.append(
                f"{gate.label} ({gate.source}:{gate.line}): --min-tests {gate.min_tests} "
                f"drifted beyond {max_slack_ratio:.0%} max slack "
                f"(collected={collected}, max_skips={gate.max_skips}, "
                f"executable={executable}, slack={slack_ratio:.1%}; "
                f"suggested new floor: {suggested})"
            )

    return errors


def test_ci_junit_min_tests_floors_parity_and_drift() -> None:
    circleci_gates = _parse_junit_result_gates(
        CIRCLECI_CONFIG_PATH.read_text(encoding="utf-8"),
        source=".circleci/config.yml",
    )
    nightly_gates = _parse_junit_result_gates(
        NIGHTLY_WORKFLOW_PATH.read_text(encoding="utf-8"),
        source=".github/workflows/nightly.yml",
    )

    ci_labels = {g.label for g in circleci_gates}
    expected_ci_labels = {
        "docs",
        "docs-windows",
        "core-linux",
        "core-windows",
        "frontend-linux-core",
        "frontend-windows-core",
        "agent-linux-core",
        "agent-windows-core",
        "frontend-linux-frontend",
        "frontend-windows-frontend",
        "mlx-linux",
        "mlx-windows",
        "agent-linux-agent",
        "agent-windows-agent",
    }
    missing_ci_labels = sorted(expected_ci_labels - ci_labels)
    assert not missing_ci_labels, (
        f".circleci/config.yml is missing expected junit-results labels: {missing_ci_labels}"
    )

    nightly_labels = {g.label for g in nightly_gates}
    expected_nightly_labels = {"nightly-core", "nightly-frontend"}
    missing_nightly_labels = sorted(expected_nightly_labels - nightly_labels)
    assert not missing_nightly_labels, (
        f".github/workflows/nightly.yml is missing expected junit-results labels: "
        f"{missing_nightly_labels}"
    )

    parity_errors = _validate_junit_floor_parity(circleci_gates, nightly_gates)
    assert not parity_errors, (
        "CI junit-results floor parity errors:\n- " + "\n- ".join(parity_errors)
    )

    docs_collected = _collect_pytest_count("tests/docs")
    docs_gates = [
        g for g in circleci_gates if g.report == "test-results/docs/results.xml"
    ]
    docs_errors = _validate_junit_floor_bounds(
        docs_gates,
        collected=docs_collected,
        max_slack_ratio=0.10,
    )

    core_collected = _collect_pytest_count("tests/core")
    core_gates = [
        g
        for g in (*circleci_gates, *nightly_gates)
        if g.report == "test-results/core/results.xml"
    ]
    core_errors = _validate_junit_floor_bounds(
        core_gates,
        collected=core_collected,
        max_slack_ratio=0.05,
    )

    bound_errors = [*docs_errors, *core_errors]
    assert not bound_errors, (
        "CI junit-results floor bound/drift errors:\n- " + "\n- ".join(bound_errors)
    )


def test_ci_junit_floor_checker_rejects_inverted_drifted_and_unsafe_floors() -> None:
    inverted_ci = """
        python .circleci/check_ci.py junit-results test-results/core/results.xml --min-tests 2780 --max-skips 1 --label core-linux
        ./.venv/Scripts/python.exe .circleci/check_ci.py junit-results test-results/core/results.xml --min-tests 2750 --max-skips 0 --label core-windows
        python .circleci/check_ci.py junit-results test-results/frontend/results.xml --min-tests 190 --max-skips << parameters.frontend-max-skips >> --label frontend-linux-frontend
        ./.venv/Scripts/python.exe .circleci/check_ci.py junit-results test-results/frontend/results.xml --min-tests 190 --max-skips << parameters.frontend-max-skips >> --label frontend-windows-frontend
    """
    mismatched_nightly = """
        python .circleci/check_ci.py junit-results test-results/core/results.xml --min-tests 2580 --max-skips 1 --label nightly-core
        python .circleci/check_ci.py junit-results test-results/frontend/results.xml --min-tests 120 --max-skips 12 --label nightly-frontend
    """
    ci_gates = _parse_junit_result_gates(inverted_ci, source="synthetic-ci.yml")
    nightly_gates = _parse_junit_result_gates(
        mismatched_nightly, source="synthetic-nightly.yml"
    )

    parity_errors = _validate_junit_floor_parity(ci_gates, nightly_gates)
    joined_parity = "\n".join(parity_errors)
    assert "Windows tests/core --min-tests floor is lower than Linux" in joined_parity
    assert "core-windows=2750" in joined_parity
    assert "core-linux=2780" in joined_parity
    assert "nightly-core=2580" in joined_parity
    assert "nightly-frontend=120" in joined_parity
    assert "frontend-linux-frontend=190" in joined_parity

    drifted_ci = """
        python .circleci/check_ci.py junit-results test-results/docs/results.xml --min-tests 40 --max-skips 0 --label docs
    """
    drifted_gates = _parse_junit_result_gates(drifted_ci, source="synthetic-ci.yml")
    drift_errors = _validate_junit_floor_bounds(
        drifted_gates, collected=54, max_slack_ratio=0.10
    )
    assert len(drift_errors) == 1
    assert "docs" in drift_errors[0]
    assert "collected=54" in drift_errors[0]
    assert "--min-tests 40" in drift_errors[0]
    assert "suggested new floor:" in drift_errors[0]

    unsafe_ci = """
        python .circleci/check_ci.py junit-results test-results/core/results.xml --min-tests 2845 --max-skips 1 --label core-linux
    """
    unsafe_gates = _parse_junit_result_gates(unsafe_ci, source="synthetic-ci.yml")
    unsafe_errors = _validate_junit_floor_bounds(
        unsafe_gates, collected=2845, max_slack_ratio=0.05
    )
    assert len(unsafe_errors) == 1
    assert "core-linux" in unsafe_errors[0]
    assert "unsafe --min-tests 2845" in unsafe_errors[0]
    assert "exceeds executable tests 2844" in unsafe_errors[0]

