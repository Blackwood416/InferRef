"""Regression tests for CLI discoverability, alignment unification, and entry points."""

from __future__ import annotations

import argparse
import ast
import subprocess
import sys
from pathlib import Path

import pytest

from inferref.cli.main import build_parser, main
from inferref.ir.version import INFERREF_VERSION

REPO_ROOT = Path(__file__).resolve().parents[2]
CLI_FILES = (
    "inferref/cli/main.py",
    "inferref/cli/align.py",
    "inferref/agent/mcp_server.py",
)

LEGACY_AGENT_ALIGNMENT_COMMANDS = (
    "alignment_init",
    "alignment_plan",
    "alignment_run",
    "alignment_status",
    "alignment_summary",
    "alignment_narrow",
    "alignment_note",
    "alignment_report",
)


def _find_subparsers_action(
    parser: argparse.ArgumentParser,
) -> argparse._SubParsersAction[argparse.ArgumentParser]:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return action
    raise AssertionError(f"parser {parser.prog!r} has no subparsers")


def test_ast_zero_missing_help_on_add_argument() -> None:
    missing: list[str] = []
    for relative in CLI_FILES:
        path = REPO_ROOT / relative
        tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"
            ):
                keywords = {kw.arg for kw in node.keywords}
                if "help" not in keywords:
                    args = ", ".join(ast.unparse(arg) for arg in node.args)
                    missing.append(f"{relative}:{node.lineno}: add_argument({args})")
    assert missing == [], f"add_argument calls missing help=: {missing}"


def test_ast_zero_spec_or_ir_section_citations_in_cli_help() -> None:
    citations: list[str] = []
    for relative in CLI_FILES:
        path = REPO_ROOT / relative
        tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            for kw in node.keywords:
                if (
                    kw.arg in ("help", "description", "epilog")
                    and isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, str)
                    and ("SPEC §" in kw.value.value or "IR §" in kw.value.value)
                ):
                    citations.append(
                        f"{relative}:{kw.lineno} ({kw.arg}): {kw.value.value!r}"
                    )
    assert citations == [], f"CLI help strings cite internal SPEC/IR sections: {citations}"


@pytest.mark.parametrize(
    ("argv", "expected_usage", "expected_subcommands"),
    [
        (["testcase"], "usage: inferref testcase", ("extract", "dedup")),
        (["contract"], "usage: inferref contract", ("list", "show", "validate")),
        (["comparator"], "usage: inferref comparator", ("list", "show")),
        (["adapter"], "usage: inferref adapter", ("scaffold",)),
        (
            ["region"],
            "usage: inferref region",
            ("list", "recommend", "create", "delete", "detect"),
        ),
        (
            ["agent"],
            "usage: inferref agent",
            ("capabilities", "context", "align"),
        ),
        (
            ["agent", "align"],
            "usage: inferref agent align",
            ("init", "plan", "run", "verify-patch", "report"),
        ),
        (
            ["agent", "alignment"],
            "usage: inferref agent align",
            ("init", "plan", "run", "verify-patch", "report"),
        ),
        (["suite"], "usage: inferref suite", ("validate", "run", "report")),
        (["scenario"], "usage: inferref scenario", ("validate", "run")),
        (
            ["align"],
            "usage: inferref align",
            ("init", "plan", "run", "verify-patch", "report"),
        ),
        (
            ["alignment"],
            "usage: inferref align",
            ("init", "plan", "run", "verify-patch", "report"),
        ),
    ],
)
def test_bare_command_groups_print_group_help_and_exit_2(
    argv: list[str],
    expected_usage: str,
    expected_subcommands: tuple[str, ...],
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = main(argv)
    out = capsys.readouterr().out
    assert rc == 2
    assert expected_usage in out
    assert "<subcommand>" in out
    for subcommand in expected_subcommands:
        assert subcommand in out


def test_bare_root_cli_prints_root_help_and_exits_2(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = main([])
    out = capsys.readouterr().out
    assert rc == 2
    assert "usage: inferref" in out
    assert "<command>" in out


def test_trace_script_args_after_double_dash_with_options() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "trace",
            "script.py",
            "-o",
            "trace/",
            "--",
            "--no-trace",
            "--flag=1",
        ]
    )
    assert args.command == "trace"
    assert args.script == "script.py"
    assert args.output == "trace/"
    assert args.script_args == ["--no-trace", "--flag=1"]


def test_align_and_alignment_share_single_parser_registration() -> None:
    parser = build_parser()
    root_sub = _find_subparsers_action(parser)
    assert root_sub.choices["align"] is root_sub.choices["alignment"]

    agent_sub = _find_subparsers_action(root_sub.choices["agent"])
    assert agent_sub.choices["align"] is agent_sub.choices["alignment"]

    # Primary agent --help hides deprecated flat agent alignment_* aliases.
    agent_help = root_sub.choices["agent"].format_help()
    for legacy in LEGACY_AGENT_ALIGNMENT_COMMANDS:
        assert legacy not in agent_help


def test_legacy_agent_alignment_aliases_preserve_contracts() -> None:
    parser = build_parser()

    note_args = parser.parse_args(
        ["agent", "alignment_note", "sess", "region:1", "milestone", "done"]
    )
    assert note_args.author == "agent"
    assert note_args.func.__name__ == "cmd_agent_alignment_note"

    run_args = parser.parse_args(
        ["agent", "alignment_run", "sess", "--adapter", "adapter.json"]
    )
    assert run_args.adapter == "adapter.json"
    assert run_args.func.__name__ == "cmd_agent_alignment_run"

    # Optional session on align verify-patch defaults to None (resolved to ./alignment).
    verify_args = parser.parse_args(["align", "verify-patch"])
    assert verify_args.session is None
    assert verify_args.func.__name__ == "cmd_align_verify_patch"


@pytest.mark.parametrize(
    "argv",
    [
        ["testcase", "extract", "trace", "--op", "1", "--region", "r", "-o", "out"],
        ["compare", "ref", "actual", "--ignore-stride", "--strict-layout"],
        [
            "suite",
            "run",
            "suite.json",
            "--adapter",
            "a.json",
            "--runs-dir",
            "runs",
            "--ignore-stride",
            "--strict-layout",
        ],
        [
            "scenario",
            "run",
            "scen",
            "--adapter",
            "a.json",
            "--runs-dir",
            "runs",
            "--ignore-stride",
            "--strict-layout",
        ],
        ["agent", "compare", "tc", "out", "--ignore-stride", "--strict-layout"],
        [
            "agent",
            "run",
            "tc",
            "--adapter",
            "a.json",
            "--ignore-stride",
            "--strict-layout",
        ],
        [
            "agent",
            "run_scenario",
            "scen",
            "--adapter",
            "a.json",
            "--ignore-stride",
            "--strict-layout",
        ],
        ["align", "run", "--ignore-stride", "--strict-layout"],
        ["alignment", "run", "--ignore-stride", "--strict-layout"],
        ["agent", "align", "run", "--ignore-stride", "--strict-layout"],
        [
            "agent",
            "alignment_run",
            "--adapter",
            "a.json",
            "--ignore-stride",
            "--strict-layout",
        ],
    ],
)
def test_mutually_exclusive_flags_exit_2(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(argv)
    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert "not allowed with argument" in err


def test_first_failure_defaults_preserved_and_documented() -> None:
    parser = build_parser()
    root_sub = _find_subparsers_action(parser)

    compare_args = parser.parse_args(["compare", "ref", "actual"])
    assert compare_args.first_failure is False
    compare_help = root_sub.choices["compare"].format_help()
    assert "default: off" in compare_help

    scenario_args = parser.parse_args(
        ["scenario", "run", "scen", "--adapter", "a.json", "--runs-dir", "runs"]
    )
    assert scenario_args.first_failure is True
    scenario_run_help = _find_subparsers_action(
        root_sub.choices["scenario"]
    ).choices["run"].format_help()
    assert "default: on" in scenario_run_help

    agent_compare_args = parser.parse_args(["agent", "compare", "tc", "out"])
    assert agent_compare_args.first_failure is True
    agent_compare_help = _find_subparsers_action(
        root_sub.choices["agent"]
    ).choices["compare"].format_help()
    assert "default: on" in agent_compare_help


@pytest.mark.parametrize(
    ("module", "flag", "expected_output"),
    [
        ("inferref", "--help", "usage: inferref"),
        ("inferref.cli.main", "--version", f"inferref {INFERREF_VERSION}"),
        (
            "inferref.agent.mcp_server",
            "--version",
            f"inferref-mcp {INFERREF_VERSION}",
        ),
        ("inferref.agent.mcp_server", "--help", "usage: inferref-mcp"),
    ],
)
def test_module_entrypoints_clean_without_runtime_warnings(
    module: str, flag: str, expected_output: str
) -> None:
    proc = subprocess.run(
        [sys.executable, "-W", "error::RuntimeWarning", "-m", module, flag],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "RuntimeWarning" not in proc.stderr
    assert expected_output in proc.stdout


def test_lazy_cli_package_exports() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import inferref.cli as cli_pkg; "
                "assert 'inferref.cli.main' not in sys.modules; "
                "assert callable(cli_pkg.build_parser); "
                "from inferref.cli import main; "
                "assert callable(main)"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
