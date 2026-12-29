"""Documentation / entrypoint parity gates for 0.14.0."""

from __future__ import annotations

import re
from pathlib import Path

from inferref.agent.evaluation import (
    ATTESTATION_VERSION,
    EVALUATION_TOOLS,
    EVALUATION_VERSION,
)
from inferref.agent.protocol import ENGINE_ADAPTER_VERSION
from inferref.cli.main import build_parser
from inferref.contracts.builtin import builtin_contracts
from inferref.ir.version import INFERREF_VERSION

REPO_ROOT = Path(__file__).resolve().parents[2]


def _read(relative: str) -> str:
    return (REPO_ROOT / relative).read_text(encoding="utf-8")


def _mcp_tools_from_source() -> list[str]:
    text = _read("inferref/agent/mcp_server.py")
    return re.findall(
        r"@server\.tool\(\)\s*\n\s*def\s+(inferref_[a-z_]+)\s*\(", text
    )


def _evaluation_mcp_tools_from_source() -> list[str]:
    text = _read("inferref/agent/evaluation_mcp.py")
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


def test_evaluation_mcp_tool_parity() -> None:
    tools = _evaluation_mcp_tools_from_source()
    assert len(tools) == 12, tools
    assert tuple(tools) == EVALUATION_TOOLS
    assert len(set(tools)) == len(tools)
    for relative in (
        "skills/inferref/references/protocol.md",
        "skills/inferref/references/cli.md",
        "README.md",
    ):
        text = _read(relative)
        missing = [tool for tool in EVALUATION_TOOLS if tool not in text]
        assert not missing, (
            f"{relative} is missing evaluation MCP tool(s): {missing}"
        )


def test_builtin_contract_parity() -> None:
    contract_ids = [contract.id for contract in builtin_contracts()]
    assert len(contract_ids) >= 57
    assert {
        "linear/mlx-affine-w2a16/v1",
        "linear/mlx-affine-w2a16-bf16/v1",
        "linear/mlx-affine-w3a16/v1",
        "linear/mlx-affine-w3a16-bf16/v1",
        "linear/mlx-affine-w4a16/v1",
        "linear/mlx-affine-w4a16-bf16/v1",
        "linear/mlx-affine-w5a16/v1",
        "linear/mlx-affine-w5a16-bf16/v1",
        "linear/mlx-affine-w6a16/v1",
        "linear/mlx-affine-w6a16-bf16/v1",
        "linear/mlx-affine-w8a16/v1",
        "linear/mlx-affine-w8a16-bf16/v1",
        "linear/mlx-mxfp4-w4a16/v1",
        "linear/mlx-mxfp4-w4a16-bf16/v1",
        "linear/mlx-mxfp8-w8a16/v1",
        "linear/mlx-mxfp8-w8a16-bf16/v1",
        "linear/mlx-nvfp4-w4a16/v1",
        "linear/mlx-nvfp4-w4a16-bf16/v1",
        "moe/mlx-switch-linear-affine-w2a16/v1",
        "moe/mlx-switch-linear-affine-w2a16-bf16/v1",
        "moe/mlx-switch-linear-affine-w3a16/v1",
        "moe/mlx-switch-linear-affine-w3a16-bf16/v1",
        "moe/mlx-switch-linear-affine-w4a16/v1",
        "moe/mlx-switch-linear-affine-w4a16-bf16/v1",
        "moe/mlx-switch-linear-affine-w5a16/v1",
        "moe/mlx-switch-linear-affine-w5a16-bf16/v1",
        "moe/mlx-switch-linear-affine-w6a16/v1",
        "moe/mlx-switch-linear-affine-w6a16-bf16/v1",
        "moe/mlx-switch-linear-affine-w8a16/v1",
        "moe/mlx-switch-linear-affine-w8a16-bf16/v1",
        "moe/mlx-switch-linear-mxfp4-w4a16/v1",
        "moe/mlx-switch-linear-mxfp4-w4a16-bf16/v1",
        "moe/mlx-switch-linear-mxfp8-w8a16/v1",
        "moe/mlx-switch-linear-mxfp8-w8a16-bf16/v1",
        "moe/mlx-switch-linear-nvfp4-w4a16/v1",
        "moe/mlx-switch-linear-nvfp4-w4a16-bf16/v1",
    } <= set(contract_ids)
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
    pyproject = _read("pyproject.toml")
    match = re.search(r'^version = "([^"]+)"', pyproject, flags=re.MULTILINE)
    assert match is not None, "pyproject.toml version is missing"
    assert match.group(1) == INFERREF_VERSION
    cmake = _read("cpp/CMakeLists.txt")
    cmake_match = re.search(
        r"project\s*\(\s*inferref_cpp\b[^)]*\bVERSION\s+([^\s)]+)",
        cmake,
        flags=re.DOTALL,
    )
    assert cmake_match is not None, "cpp/CMakeLists.txt version is missing"
    assert cmake_match.group(1) == INFERREF_VERSION
    assert (REPO_ROOT / "docs" / "releases" / f"{INFERREF_VERSION}.md").is_file()
    assert f"docs/releases/{INFERREF_VERSION}.md" in readme
    assert f"inferref-skill-{INFERREF_VERSION}.tar.gz" in readme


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
