"""Regression checks for README CLI table drift and repository path hygiene."""

from __future__ import annotations

import argparse
import re
import subprocess
from collections.abc import Iterable
from pathlib import Path

from inferref.cli.main import build_parser

REPO_ROOT = Path(__file__).resolve().parents[2]
README_PATH = REPO_ROOT / "README.md"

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


def test_readme_cli_table_covers_all_top_level_subcommands() -> None:
    readme_text = README_PATH.read_text(encoding="utf-8")
    cli_section = _extract_markdown_section(readme_text, "CLI")
    documented = set(re.findall(r"`inferref\s+([a-z][a-z0-9_-]*)\b", cli_section))
    expected = _top_level_cli_subcommands()
    missing = sorted(expected - documented)
    assert not missing, (
        f"README.md ## CLI section is missing top-level subcommands: {missing}"
    )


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
