"""Validate the InferRef agent workflow guide and Codex skill package.

Stdlib-only. Run from the repository root:

    python scripts/check_agent_workflow_skill.py [--repo <root>]

Checks:

1. ``docs/AGENT_WORKFLOW.md``, ``skills/inferref/SKILL.md``, and every file
   linked from the skill's references table exist.
2. ``SKILL.md`` frontmatter has ``name: inferref`` and a non-empty
   ``description``.
3. Every ``inferref <subcommand>`` and ``inferref_<tool>`` name mentioned in
   code spans of the guide, skill, and references exists in the current CLI
   (verified against ``python -m inferref.cli.main`` help) and in the Agent
   capabilities ``mcp_tools`` list. Flags used with each command are checked
   against that command's own help output.
4. No scanned file contains author-machine absolute paths or credential-like
   values.

Exit code is 0 when every check passes and 1 otherwise.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import json
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

GUIDE_REL = Path("docs") / "AGENT_WORKFLOW.md"
SKILL_REL = Path("skills") / "inferref" / "SKILL.md"
OPENAI_YAML_REL = Path("skills") / "inferref" / "agents" / "openai.yaml"
SKILL_DIR_REL = Path("skills") / "inferref"
CLI_REF_REL = SKILL_DIR_REL / "references" / "cli.md"
MCP_SERVER_REL = Path("inferref") / "agent" / "mcp_server.py"

_PATH_PATTERNS = (
    (re.compile(r"E:\\RiderProjects", re.IGNORECASE), "author machine path"),
    (re.compile(r"C:\\Users", re.IGNORECASE), "absolute Windows user path"),
    (re.compile(r"C:/Users"), "absolute Windows user path"),
    (re.compile(r"/Users/"), "absolute macOS user path"),
    (re.compile(r"/home/"), "absolute Linux user path"),
    (re.compile(r"\b[A-Za-z]:\\"), "absolute drive path"),
)

_CREDENTIAL_PATTERNS = (
    re.compile(
        r"\b(?:api[_-]?key|password|passwd|secret)\b\s*[:=]\s*\S+",
        re.IGNORECASE,
    ),
    re.compile(r"\bsk-[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bbearer\s+[A-Za-z0-9._~+/-]+=*", re.IGNORECASE),
)

_COMMAND_RE = re.compile(
    r"\binferref\b((?:\s+[a-z][a-z0-9_-]*(?![A-Za-z0-9_./:\\-]))+)"
)
_FLAG_RE = re.compile(r"(?<![A-Za-z0-9])(--[a-z][a-z0-9-]*|-[a-z])(?![A-Za-z0-9])")
_MCP_CALL_RE = re.compile(r"\b(inferref_[a-z_]+)\(([^()\n]*)\)")


class MetadataProbeError(RuntimeError):
    """Raised when CLI or MCP metadata cannot be collected reliably."""


@dataclasses.dataclass(frozen=True)
class CliMetadata:
    subcommands: dict[tuple[str, ...], frozenset[str]]
    command_flags: dict[tuple[str, ...], frozenset[str]]
    mcp_tools: frozenset[str]
    mcp_tool_params: dict[str, frozenset[str]] = dataclasses.field(
        default_factory=dict
    )


_METADATA_PROBE = r"""
import argparse
import json
import re
import sys

repo = sys.argv[1]
flag_re = re.compile(r"(?<![A-Za-z0-9])(--[a-z][a-z0-9-]*|-[a-z])(?![A-Za-z0-9])")

if repo not in sys.path:
    sys.path.insert(0, repo)

from inferref.agent import capabilities
from inferref.cli.main import build_parser


def _subparsers_action(parser):
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return action
    return None


def _parser_flags(parser):
    return sorted(set(flag_re.findall(parser.format_help())))


subcommands = {}
command_flags = {}


def _walk(parser, path):
    key = " ".join(path)
    command_flags[key] = _parser_flags(parser)
    sub_action = _subparsers_action(parser)
    if sub_action is None:
        return
    choices = sub_action.choices or {}
    subcommands[key] = sorted(choices.keys())
    for name, sub_parser in choices.items():
        _walk(sub_parser, (*path, name))


_walk(build_parser(), ())

payload = capabilities().to_dict()
mcp_tools = sorted(set(payload.get("data", {}).get("mcp_tools", [])))

print(
    json.dumps(
        {
            "subcommands": subcommands,
            "command_flags": command_flags,
            "mcp_tools": mcp_tools,
        }
    )
)
"""


def _is_server_tool_decorator(decorator: ast.expr) -> bool:
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    return (
        isinstance(target, ast.Attribute)
        and target.attr == "tool"
        and isinstance(target.value, ast.Name)
        and target.value.id == "server"
    )


def load_mcp_tool_params(repo: Path = REPO_ROOT) -> dict[str, frozenset[str]]:
    """Parse @server.tool() function parameter names via stdlib ast."""
    server_path = repo / MCP_SERVER_REL
    try:
        source = server_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise MetadataProbeError(
            f"failed to read MCP server source {MCP_SERVER_REL.as_posix()}: {exc}"
        ) from exc
    try:
        tree = ast.parse(source, filename=str(server_path))
    except SyntaxError as exc:
        raise MetadataProbeError(
            f"failed to parse MCP server source {MCP_SERVER_REL.as_posix()}: {exc}"
        ) from exc

    tool_params: dict[str, frozenset[str]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not any(_is_server_tool_decorator(dec) for dec in node.decorator_list):
            continue
        params = frozenset(
            arg.arg
            for arg in (
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
            )
        )
        tool_params[node.name] = params

    if not tool_params:
        raise MetadataProbeError(
            f"no @server.tool() definitions found in {MCP_SERVER_REL.as_posix()}"
        )
    return tool_params


def load_cli_metadata(repo: Path = REPO_ROOT) -> CliMetadata:
    """Collect CLI subcommands, per-command flags, and MCP tool metadata."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _METADATA_PROBE,
            str(repo),
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        stderr = result.stderr.strip() or "<no stderr>"
        raise MetadataProbeError(
            f"CLI metadata probe failed with exit code {result.returncode}: {stderr}"
        )
    try:
        raw = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        stderr = result.stderr.strip()
        detail = f"; stderr: {stderr}" if stderr else ""
        raise MetadataProbeError(
            f"CLI metadata probe emitted invalid JSON: {exc}{detail}"
        ) from exc
    if not isinstance(raw, dict):
        raise MetadataProbeError(
            f"CLI metadata probe emitted non-object JSON: {type(raw).__name__}"
        )

    subcommands: dict[tuple[str, ...], frozenset[str]] = {
        tuple(key.split()): frozenset(children)
        for key, children in raw.get("subcommands", {}).items()
    }
    command_flags: dict[tuple[str, ...], frozenset[str]] = {
        tuple(key.split()): frozenset(flag_list)
        for key, flag_list in raw.get("command_flags", {}).items()
    }
    mcp_tool_params = load_mcp_tool_params(repo)

    return CliMetadata(
        subcommands=subcommands,
        command_flags=command_flags,
        mcp_tools=frozenset(raw.get("mcp_tools", ())),
        mcp_tool_params=mcp_tool_params,
    )


def main(
    argv: list[str] | None = None,
    *,
    metadata: CliMetadata | None = None,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo",
        default=str(REPO_ROOT),
        help="repository root whose guide/skill files are checked "
        "(default: the repository containing this script)",
    )
    args = parser.parse_args(argv)
    repo = Path(args.repo).resolve()
    errors: list[str] = []
    mentions: tuple[
        set[tuple[str, ...]],
        set[str],
        dict[tuple[str, ...], set[str]],
    ] = (
        set(),
        set(),
        {},
    )

    _check_required_files(repo, errors)
    skill_path = repo / SKILL_REL
    if skill_path.is_file():
        skill_text = skill_path.read_text(encoding="utf-8")
        _check_frontmatter(skill_text, errors)
    _check_reference_links(repo, errors)

    files = _scanned_files(repo)
    if files:
        _check_cleanliness(files, errors, repo=repo)
        mentions = _extract_mentions(files)
        resolved_metadata = metadata
        if resolved_metadata is None:
            try:
                resolved_metadata = load_cli_metadata(repo)
            except MetadataProbeError as exc:
                errors.append(str(exc))
        if resolved_metadata is not None:
            _check_commands(mentions, errors, metadata=resolved_metadata, repo=repo)
            _check_mcp_signatures(repo, errors, metadata=resolved_metadata)

    if errors:
        for message in errors:
            print(f"ERROR: {message}", file=sys.stderr)
        print(
            f"FAIL: {len(errors)} agent workflow check(s) failed",
            file=sys.stderr,
        )
        return 1
    print(
        "OK: agent workflow checks passed "
        f"({len(files)} file(s), {len(mentions[0])} command mention(s), "
        f"{sum(len(flags) for flags in mentions[2].values())} flag mention(s), "
        f"{len(mentions[1])} MCP tool mention(s))"
    )
    return 0


def _check_required_files(repo: Path, errors: list[str]) -> None:
    required = (
        (GUIDE_REL, "guide is missing; Task A1 must create it"),
        (SKILL_REL, "skill SKILL.md is missing; Task A2 must create it"),
        (OPENAI_YAML_REL, "skill agents/openai.yaml is missing"),
    )
    for relative, reason in required:
        if not (repo / relative).is_file():
            errors.append(f"{relative.as_posix()}: {reason}")


def _check_frontmatter(skill_text: str, errors: list[str]) -> None:
    frontmatter = _parse_frontmatter(skill_text)
    if not frontmatter:
        errors.append(f"{SKILL_REL.as_posix()}: frontmatter is missing or malformed")
        return
    if frontmatter.get("name") != "inferref":
        errors.append(
            f"{SKILL_REL.as_posix()}: frontmatter name must be 'inferref', "
            f"got {frontmatter.get('name')!r}"
        )
    if not frontmatter.get("description"):
        errors.append(
            f"{SKILL_REL.as_posix()}: frontmatter description must be non-empty"
        )


def _skill_markdown_files(repo: Path) -> list[Path]:
    files: list[Path] = []
    skill_path = repo / SKILL_REL
    if skill_path.is_file():
        files.append(skill_path)
    references = repo / SKILL_DIR_REL / "references"
    if references.is_dir():
        files.extend(sorted(references.glob("*.md")))
    return files


def _check_reference_links(repo: Path, errors: list[str]) -> None:
    bundle_root = (repo / SKILL_DIR_REL).resolve()
    for doc_path in _skill_markdown_files(repo):
        rel_doc = _display(doc_path, repo)
        text = doc_path.read_text(encoding="utf-8")
        for raw_link in re.findall(r"\[[^\]]+\]\(([^)]+)\)", text):
            link = raw_link.strip()
            if link.startswith(("http://", "https://", "#", "mailto:")):
                continue
            # Strip optional markdown link title and fragment/query suffix.
            link_path = link.split()[0].split("#", 1)[0].split("?", 1)[0].strip()
            if not link_path:
                continue
            target = (doc_path.parent / link_path).resolve()
            if not target.is_relative_to(bundle_root):
                errors.append(
                    f"{rel_doc}: relative link escapes "
                    f"{SKILL_DIR_REL.as_posix()}: {link}"
                )
                continue
            if not target.is_file():
                errors.append(
                    f"{rel_doc}: referenced file does not exist: {link}"
                )


def _scanned_files(repo: Path) -> list[Path]:
    files = []
    for relative in (GUIDE_REL, SKILL_REL):
        path = repo / relative
        if path.is_file():
            files.append(path)
    references = repo / SKILL_DIR_REL / "references"
    if references.is_dir():
        files.extend(sorted(references.glob("*.md")))
    return files


def _check_cleanliness(
    files: list[Path],
    errors: list[str],
    repo: Path = REPO_ROOT,
) -> None:
    for path in files:
        text = path.read_text(encoding="utf-8")
        for pattern, label in _PATH_PATTERNS:
            match = pattern.search(text)
            if match is not None:
                errors.append(
                    f"{_display(path, repo)}: contains {label}: "
                    f"{match.group(0)!r}"
                )
        for pattern in _CREDENTIAL_PATTERNS:
            match = pattern.search(text)
            if match is not None:
                errors.append(
                    f"{_display(path, repo)}: contains credential-like value: "
                    f"{match.group(0)!r}"
                )


def _extract_mentions(
    files: list[Path],
) -> tuple[
    set[tuple[str, ...]], set[str], dict[tuple[str, ...], set[str]]
]:
    commands: set[tuple[str, ...]] = set()
    tools: set[str] = set()
    flags: dict[tuple[str, ...], set[str]] = {}
    for path in files:
        text = path.read_text(encoding="utf-8")
        for kind, span in _code_spans(text):
            for command, line_flags in _span_commands((kind, span)):
                commands.add(command)
                flags.setdefault(command, set()).update(line_flags)
            for tool_match in re.finditer(r"\binferref_[a-z_]+\b", span):
                tool = tool_match.group(0)
                if tool in {"inferref_full", "inferref_status_only"}:
                    continue
                # Skip JSON field names such as "inferref_version".
                if (
                    span[tool_match.start() - 1 : tool_match.start()] == '"'
                    and span[tool_match.end() : tool_match.end() + 1] == '"'
                ):
                    continue
                tools.add(tool)
    return commands, tools, flags


def _check_commands(
    mentions: tuple[
        set[tuple[str, ...]],
        set[str],
        dict[tuple[str, ...], set[str]],
    ],
    errors: list[str],
    *,
    metadata: CliMetadata | None = None,
    repo: Path = REPO_ROOT,
) -> None:
    commands, tools, flags = mentions
    if metadata is None:
        try:
            metadata = load_cli_metadata(repo)
        except MetadataProbeError as exc:
            errors.append(str(exc))
            return

    subcommands = metadata.subcommands
    command_flags = metadata.command_flags
    mcp_tools = metadata.mcp_tools

    for tokens in sorted(commands):
        path: tuple[str, ...] = ()
        unknown = False
        for token in tokens:
            if path not in subcommands:
                # Reached a leaf parser; remaining tokens are positional arguments.
                break
            if token not in subcommands[path]:
                bad_path = (*path, token)
                kind = "command" if not path else "subcommand"
                errors.append(f"unknown CLI {kind}: inferref {' '.join(bad_path)}")
                path = bad_path
                unknown = True
                break
            path = (*path, token)

        known_flags = (
            frozenset() if unknown else command_flags.get(path, frozenset())
        )
        rendered = f"inferref {' '.join(path)}"
        for flag in sorted(flags.get(tokens, ())):
            if flag not in known_flags:
                errors.append(f"unknown flag {flag!r} for {rendered}")
    for tool in sorted(tools):
        if tool not in mcp_tools:
            errors.append(f"unknown MCP tool: {tool}")


def _parse_mcp_call_params(raw_args: str) -> set[str]:
    params: set[str] = set()
    for chunk in raw_args.split(","):
        token = chunk.strip()
        if not token or token == "...":
            continue
        if "=" in token:
            token = token.split("=", 1)[0].strip()
        for alt in token.split("|"):
            name = alt.strip()
            if name and name != "...":
                params.add(name)
    return params


def _check_mcp_signatures(
    repo: Path,
    errors: list[str],
    *,
    metadata: CliMetadata,
) -> None:
    cli_ref_path = repo / CLI_REF_REL
    if not cli_ref_path.is_file():
        return
    text = cli_ref_path.read_text(encoding="utf-8")
    rel_cli = CLI_REF_REL.as_posix()
    for _, span in _code_spans(text):
        for match in _MCP_CALL_RE.finditer(span):
            tool_name = match.group(1)
            raw_args = match.group(2)
            expected_params = metadata.mcp_tool_params.get(tool_name)
            if expected_params is None:
                if tool_name in metadata.mcp_tools:
                    errors.append(
                        f"{rel_cli}: MCP tool {tool_name} has no parsed "
                        f"signature in {MCP_SERVER_REL.as_posix()}"
                    )
                continue
            documented_params = _parse_mcp_call_params(raw_args)
            for param in sorted(documented_params - expected_params):
                errors.append(
                    f"{rel_cli}: unknown MCP parameter {param!r} for {tool_name}"
                )
            for param in sorted(expected_params - documented_params):
                errors.append(
                    f"{rel_cli}: missing MCP parameter {param!r} for {tool_name}"
                )


def _code_spans(text: str) -> list[tuple[str, str]]:
    spans: list[tuple[str, str]] = []
    for match in re.finditer(r"```.*?```", text, flags=re.DOTALL):
        spans.append(("block", match.group(0)[3:-3]))
    for match in re.finditer(r"`([^`\n]+)`", text):
        spans.append(("inline", match.group(1)))
    return spans


def _is_continuation_line(line: str) -> bool:
    return line.rstrip().endswith(("\\", "`"))


def _span_commands(
    span: tuple[str, str],
) -> list[tuple[tuple[str, ...], set[str]]]:
    kind, content = span
    result: list[tuple[tuple[str, ...], set[str]]] = []
    if kind == "inline":
        match = _COMMAND_RE.search(content)
        if match is not None:
            tokens = tuple(match.group(1).split())
            result.append((tokens, _line_flags(content)))
        return result
    current: tuple[str, ...] | None = None
    for line in content.splitlines():
        match = _COMMAND_RE.search(line)
        if match is not None:
            command = tuple(match.group(1).split())
            result.append((command, _line_flags(line)))
            current = command if _is_continuation_line(line) else None
            continue
        if not line.strip():
            current = None
            continue
        if current is not None:
            result.append((current, _line_flags(line)))
            if not _is_continuation_line(line):
                current = None
    return result


def _line_flags(line: str) -> set[str]:
    # Stop at the `--` end-of-options separator so pass-through script args
    # (e.g. `inferref trace script.py ... -- --no-trace`) are not checked as
    # flags of the inferref subcommand itself.
    before_passthrough = re.split(r"(?:^|\s)--(?:\s|$)", line, maxsplit=1)[0]
    return set(_FLAG_RE.findall(before_passthrough))


def _parse_frontmatter(text: str) -> dict[str, str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    end = next(
        (index for index in range(1, len(lines)) if lines[index].strip() == "---"),
        None,
    )
    if end is None:
        return {}
    frontmatter: dict[str, str] = {}
    for line in lines[1:end]:
        match = re.match(r"^([A-Za-z_]+):\s*(.*)$", line)
        if match is not None:
            value = match.group(2).strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            frontmatter[match.group(1)] = value
    return frontmatter


def _display(path: Path, root: Path = REPO_ROOT) -> str:
    try:
        return str(path.relative_to(root)).replace("\\", "/")
    except ValueError:
        return str(path)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
