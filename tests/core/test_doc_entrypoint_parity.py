"""Documentation / entrypoint parity gates for 0.13.2."""

from __future__ import annotations

import re
from pathlib import Path

from inferref.agent.evaluation import ATTESTATION_VERSION, EVALUATION_VERSION
from inferref.agent.protocol import ENGINE_ADAPTER_VERSION
from inferref.cli.main import build_parser
from inferref.contracts.builtin import builtin_contracts

REPO_ROOT = Path(__file__).resolve().parents[2]


def _read(relative: str) -> str:
    return (REPO_ROOT / relative).read_text(encoding="utf-8")


def _mcp_tools_from_source() -> list[str]:
    text = _read("inferref/agent/mcp_server.py")
    return re.findall(
        r"@server\.tool\(\)\s*\n\s*def\s+(inferref_[a-z_]+)\s*\(", text
    )


def test_mcp_tool_parity() -> None:
    tools = _mcp_tools_from_source()
    assert len(tools) == 15, tools
    assert len(set(tools)) == len(tools)
    readme = _read("README.md")
    protocol = _read("skills/inferref/references/protocol.md")
    for tool in tools:
        assert tool in readme, f"README.md is missing MCP tool {tool}"
        assert tool in protocol, f"protocol.md is missing MCP tool {tool}"


def test_builtin_contract_parity() -> None:
    contract_ids = [contract.id for contract in builtin_contracts()]
    assert len(contract_ids) >= 21
    corpus_parts = [
        _read("docs/AGENT_WORKFLOW.md"),
    ]
    skill_root = REPO_ROOT / "skills" / "inferref"
    corpus_parts.extend(
        path.read_text(encoding="utf-8")
        for path in sorted(skill_root.rglob("*.md"))
    )
    corpus = "\n".join(corpus_parts)
    missing = [contract_id for contract_id in contract_ids if contract_id not in corpus]
    assert not missing, f"skill/docs missing built-in contracts: {missing}"


def test_version_constant_parity() -> None:
    readme = _read("README.md")
    adapter = _read("skills/inferref/references/adapter.md")
    assert f"Engine Adapter v{ENGINE_ADAPTER_VERSION}" in readme
    assert f"Evaluation v{EVALUATION_VERSION}" in readme
    assert f"Attestation v{ATTESTATION_VERSION}" in readme
    assert f"Engine Adapter v{ENGINE_ADAPTER_VERSION}" in adapter
    assert f'"format_version": "{ENGINE_ADAPTER_VERSION}"' in adapter


def test_cli_alignment_verify_patch_parity() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "align",
            "verify-patch",
            "session-dir",
            "--rebuild",
            "--no-neighbors",
            "--adapter",
            "adapter.json",
            "--json",
        ]
    )
    assert args.func.__name__ == "cmd_align_verify_patch"
    assert args.session == "session-dir"
    assert args.rebuild is True
    assert args.no_neighbors is True
    assert args.adapter == "adapter.json"
    assert args.json is True
    cli = _read("skills/inferref/references/cli.md")
    assert "inferref align verify-patch" in cli


def test_readme_has_no_relative_markdown_links() -> None:
    readme = _read("README.md")
    targets = re.findall(r"\]\(([^)]+)\)", readme)
    assert targets, "README.md should contain Markdown links"
    relative = [
        target
        for target in targets
        if not re.match(r"^(https?://|mailto:|#)", target)
    ]
    assert relative == [], f"relative Markdown links in README.md: {relative}"
