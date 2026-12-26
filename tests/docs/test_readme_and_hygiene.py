"""Regression checks for README CLI table drift and repository path hygiene."""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

from inferref.cli.main import build_parser

REPO_ROOT = Path(__file__).resolve().parents[2]
README_PATH = REPO_ROOT / "README.md"

_AUTHOR_PATH_RE = re.compile(r"E:[/\\]RiderProjects", re.IGNORECASE)

# Files that intentionally reference the author-machine path pattern as part of
# negative-test fixtures or the path-hygiene checker itself.
_ALLOWED_AUTHOR_PATH_FILES = frozenset(
    {
        "scripts/check_agent_workflow_skill.py",
        "tests/docs/test_agent_workflow_skill.py",
        "tests/docs/test_readme_and_hygiene.py",
    }
)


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


def _tracked_python_files() -> list[Path]:
    result = subprocess.run(
        ["git", "ls-files", "--", "*.py"],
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
    files: list[Path] = []
    for root_name in ("inferref", "tests", "scripts", "examples"):
        root_dir = REPO_ROOT / root_name
        if root_dir.is_dir():
            files.extend(sorted(root_dir.rglob("*.py")))
    return files


def test_readme_cli_table_covers_all_top_level_subcommands() -> None:
    readme_text = README_PATH.read_text(encoding="utf-8")
    cli_section = _extract_markdown_section(readme_text, "CLI")
    documented = set(re.findall(r"`inferref\s+([a-z][a-z0-9_-]*)\b", cli_section))
    expected = _top_level_cli_subcommands()
    missing = sorted(expected - documented)
    assert not missing, (
        f"README.md ## CLI section is missing top-level subcommands: {missing}"
    )


def test_tracked_python_files_have_no_hardcoded_author_paths() -> None:
    offenders: list[str] = []
    for path in _tracked_python_files():
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel in _ALLOWED_AUTHOR_PATH_FILES:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if _AUTHOR_PATH_RE.search(line):
                offenders.append(f"{rel}:{lineno}: {line.strip()}")
    assert not offenders, (
        "Hardcoded author machine path found in tracked Python files:\n"
        + "\n".join(offenders)
    )
