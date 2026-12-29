"""Automated documentation drift guardrails for CLI, env vars, CMake, and workflows.

Runs in tests/core style: no PyTorch and no MCP package are imported.
Historical snapshots under docs/spec/, docs/releases/, and docs/dev/status/
are intentionally excluded from active documentation parity assertions.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import shlex
import subprocess
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np

from inferref.agent import EngineAdapter, run_engine
from inferref.cli.main import build_parser
from inferref.contracts.schema import build_contract
from inferref.tensor import codec

REPO_ROOT = Path(__file__).resolve().parents[2]
CLI_DOC_PATH = REPO_ROOT / "skills" / "inferref" / "references" / "cli.md"
WORKFLOWS_DOC_PATH = REPO_ROOT / "skills" / "inferref" / "references" / "workflows.md"
EXTENDING_DOC_PATH = REPO_ROOT / "docs" / "EXTENDING.md"
CMAKE_PATH = REPO_ROOT / "cpp" / "CMakeLists.txt"
MINI_LLAMA_MODEL_PATH = REPO_ROOT / "examples" / "mini_llama" / "model.py"
MINI_LLAMA_TRACE_SCRIPT_PATH = REPO_ROOT / "examples" / "mini_llama" / "run_trace.py"

_EXCLUDED_DOC_PREFIXES = (
    ".git/",
    "docs/spec/",
    "docs/releases/",
    "docs/dev/status/",
)

_ENV_SCAN_SUFFIXES = frozenset({".py", ".ps1", ".sh", ".yml", ".yaml"})
_ENV_SCAN_EXCLUDED_PREFIXES = (
    ".git/",
    "docs/",
    "skills/",
    "cpp/include/",
)
_ENV_SCAN_EXCLUDED_FILES = frozenset(
    {
        "tests/docs/test_docs_drift_guardrails.py",
    }
)

_ENV_VAR_PATTERNS = (
    re.compile(r'os\.environ(?:\.get)?\s*[\(\[]\s*["\'](INFERREF_[A-Z0-9_]+)["\']'),
    re.compile(r'os\.getenv\s*\(\s*["\'](INFERREF_[A-Z0-9_]+)["\']'),
    re.compile(r'["\'](INFERREF_[A-Z0-9_]+)["\']\s*:'),
    re.compile(r"\$env:(INFERREF_[A-Z0-9_]+)"),
    re.compile(r"\b(INFERREF_[A-Z0-9_]+)\s*="),
    re.compile(r"(?:env|vars|secrets)\.(INFERREF_[A-Z0-9_]+)"),
    re.compile(r"\$\{(INFERREF_[A-Z0-9_]+)\}"),
    re.compile(r'monkeypatch\.setenv\s*\(\s*["\'](INFERREF_[A-Z0-9_]+)["\']'),
)

# Narrow, explicitly documented allowlist for internal or test-only INFERREF_*
# environment variables that do not need active documentation. Currently empty
# because all 19 INFERREF_* environment variables are documented in active docs.
_INTERNAL_ENV_VAR_ALLOWLIST: dict[str, str] = {}

_CMAKE_OPTION_RE = re.compile(
    r'option\(\s*(INFERREF_[A-Z0-9_]+)\s+"([^"]*)"\s+([^)]+)\)'
)
_COMPARE_SYNOPSIS_RE = re.compile(r"^\s*-\s*`inferref compare\b", re.MULTILINE)


def _iter_active_doc_paths(repo_root: Path = REPO_ROOT) -> list[Path]:
    result = subprocess.run(
        ["git", "ls-files", "--", "*.md"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode == 0:
        candidates = [
            repo_root / rel
            for rel in result.stdout.splitlines()
            if rel.strip() and (repo_root / rel).is_file()
        ]
    else:
        candidates = sorted(repo_root.rglob("*.md"))

    active: list[Path] = []
    for path in sorted(set(candidates)):
        rel = path.relative_to(repo_root).as_posix()
        if any(rel.startswith(prefix) for prefix in _EXCLUDED_DOC_PREFIXES):
            continue
        active.append(path)
    return active


def _combined_active_doc_text(repo_root: Path = REPO_ROOT) -> str:
    return "\n".join(
        path.read_text(encoding="utf-8", errors="replace")
        for path in _iter_active_doc_paths(repo_root)
    )


def _all_long_cli_flags(parser: argparse.ArgumentParser | None = None) -> set[str]:
    root = parser if parser is not None else build_parser()
    flags: set[str] = set()

    def _walk(current: argparse.ArgumentParser) -> None:
        for action in current._actions:
            if isinstance(action, argparse._SubParsersAction):
                for subparser in action.choices.values():
                    _walk(subparser)
            else:
                for opt in action.option_strings:
                    if opt.startswith("--") and opt != "--help":
                        flags.add(opt)

    _walk(root)
    return flags


def _check_cli_doc_parity(cli_doc_text: str, expected_flags: Iterable[str]) -> list[str]:
    errors: list[str] = []
    if _COMPARE_SYNOPSIS_RE.search(cli_doc_text) is None:
        errors.append("skills/inferref/references/cli.md is missing a dedicated 'inferref compare' synopsis")
    missing_flags = sorted(
        flag for flag in expected_flags if flag not in cli_doc_text
    )
    for flag in missing_flags:
        errors.append(f"CLI flag missing from skills/inferref/references/cli.md: {flag}")
    return errors


def _discover_env_vars(repo_root: Path = REPO_ROOT) -> set[str]:
    result = subprocess.run(
        ["git", "ls-files"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode == 0:
        files = [
            repo_root / rel
            for rel in result.stdout.splitlines()
            if rel.strip() and (repo_root / rel).is_file()
        ]
    else:
        files = [p for p in repo_root.rglob("*") if p.is_file()]

    found: set[str] = set()
    for path in files:
        if path.suffix not in _ENV_SCAN_SUFFIXES:
            continue
        rel = path.relative_to(repo_root).as_posix()
        if rel in _ENV_SCAN_EXCLUDED_FILES:
            continue
        if any(rel.startswith(prefix) for prefix in _ENV_SCAN_EXCLUDED_PREFIXES):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for line in text.splitlines():
            for pattern in _ENV_VAR_PATTERNS:
                for match in pattern.finditer(line):
                    name = match.group(1)
                    if name == "INFERREF_VERSION":
                        continue
                    found.add(name)
    return found


def _check_env_var_doc_parity(
    active_doc_text: str,
    env_vars: Iterable[str],
    allowlist: Mapping[str, str] = _INTERNAL_ENV_VAR_ALLOWLIST,
) -> list[str]:
    missing = sorted(
        name
        for name in env_vars
        if name not in allowlist and name not in active_doc_text
    )
    return [f"INFERREF_* environment variable missing from active docs: {name}" for name in missing]


def _discover_cmake_options(cmake_text: str) -> set[str]:
    return {match.group(1) for match in _CMAKE_OPTION_RE.finditer(cmake_text)}


def _check_cmake_option_doc_parity(
    active_doc_text: str, cmake_options: Iterable[str]
) -> list[str]:
    missing = sorted(opt for opt in cmake_options if opt not in active_doc_text)
    return [f"CMake option missing from active docs: {opt}" for opt in missing]


def _extract_markdown_section(text: str, heading_prefix: str) -> str:
    pattern = re.compile(
        rf"^## {re.escape(heading_prefix)}.*?$(.*?)(?:^## |\Z)",
        re.MULTILINE | re.DOTALL,
    )
    match = pattern.search(text)
    assert match is not None, f"Missing markdown section '## {heading_prefix}'"
    return match.group(1)


def _extract_workflow_section2_commands(workflows_text: str) -> list[str]:
    section = _extract_markdown_section(
        workflows_text, "2. Extract a failing region from a trace and isolate it"
    )
    commands: list[str] = []
    for block in re.findall(r"```[^\n]*\n(.*?)```", section, flags=re.DOTALL):
        for raw_line in block.splitlines():
            line = raw_line.strip()
            if line.startswith("inferref "):
                commands.append(line)
    return commands


def _validate_workflow_section2(
    workflows_text: str, repo_root: Path = REPO_ROOT
) -> list[str]:
    errors: list[str] = []
    commands = _extract_workflow_section2_commands(workflows_text)
    if not commands:
        return ["workflows.md Section 2 contains no inferref commands"]

    parser = build_parser()
    trace_args: argparse.Namespace | None = None
    extract_args: argparse.Namespace | None = None
    run_args: argparse.Namespace | None = None

    for cmd in commands:
        tokens = shlex.split(cmd.replace("<region>", "RoPE@layers.0.attn"))
        assert tokens[0] == "inferref"
        try:
            parsed = parser.parse_args(tokens[1:])
        except SystemExit as exc:
            errors.append(f"Command failed argparse validation ({exc.code}): {cmd}")
            continue
        if parsed.command == "trace":
            trace_args = parsed
        elif parsed.command == "agent" and getattr(parsed, "agent_command", None) == "extract":
            extract_args = parsed
        elif parsed.command == "agent" and getattr(parsed, "agent_command", None) == "run":
            run_args = parsed

    if trace_args is None:
        errors.append("workflows.md Section 2 is missing an 'inferref trace' command")
    else:
        if trace_args.capture_tensors not in {"all", "full"}:
            errors.append(
                "workflows.md Section 2 trace command must pass '--capture-tensors all' "
                f"(got {trace_args.capture_tensors!r})"
            )
        if "--no-trace" not in list(trace_args.script_args):
            errors.append(
                "workflows.md Section 2 trace command must pass '-- --no-trace' to "
                "avoid double-tracing examples/mini_llama/run_trace.py"
            )

    if extract_args is None:
        errors.append("workflows.md Section 2 is missing an 'inferref agent extract' command")
    else:
        if extract_args.input_names != "cos,sin,query,key":
            errors.append(
                "workflows.md Section 2 extract command must pass "
                f"'--input-names cos,sin,query,key' (got {extract_args.input_names!r})"
            )
        if extract_args.output_names != "q_embed,k_embed":
            errors.append(
                "workflows.md Section 2 extract command must pass "
                f"'--output-names q_embed,k_embed' (got {extract_args.output_names!r})"
            )
        if "rope/rotate-half/v1" not in list(extract_args.contract or ()):
            errors.append(
                "workflows.md Section 2 extract command must pass "
                f"'--contract rope/rotate-half/v1' (got {extract_args.contract!r})"
            )

    if run_args is None:
        errors.append("workflows.md Section 2 is missing an 'inferref agent run' command")
    else:
        adapter_rel = str(run_args.adapter).replace("\\", "/")
        if adapter_rel != "examples/engine_sim/rope_numpy.alias.adapter.json":
            errors.append(
                "workflows.md Section 2 run command must use "
                "'examples/engine_sim/rope_numpy.alias.adapter.json' "
                f"(got {adapter_rel!r})"
            )
        adapter_path = repo_root / adapter_rel
        if not adapter_path.is_file():
            errors.append(f"workflows.md Section 2 adapter does not exist: {adapter_rel}")
        else:
            adapter = EngineAdapter.load(adapter_path)
            if "alias_effects" not in adapter.capabilities.features:
                errors.append(
                    f"workflows.md Section 2 adapter {adapter_rel!r} must declare 'alias_effects'"
                )

    return errors


def _write_synthetic_rope_testcase(case_dir: Path) -> Path:
    """Create a numpy-only standalone RoPE testcase requiring alias_effects."""
    rng = np.random.default_rng(0)
    batch, num_heads, num_kv_heads, seq_len, head_dim = 1, 4, 2, 8, 16
    cos = rng.standard_normal((seq_len, head_dim), dtype=np.float32)
    sin = rng.standard_normal((seq_len, head_dim), dtype=np.float32)
    query = rng.standard_normal((batch, num_heads, seq_len, head_dim), dtype=np.float32)
    key = rng.standard_normal((batch, num_kv_heads, seq_len, head_dim), dtype=np.float32)

    def _rotate_half(x: np.ndarray) -> np.ndarray:
        half = x.shape[-1] // 2
        return np.concatenate((-x[..., half:], x[..., :half]), axis=-1)

    cos_b = cos[None, None, :, :]
    sin_b = sin[None, None, :, :]
    q_embed = (query * cos_b + _rotate_half(query) * sin_b).astype(np.float32)
    k_embed = (key * cos_b + _rotate_half(key) * sin_b).astype(np.float32)

    inputs_dir = case_dir / "inputs"
    ref_dir = case_dir / "reference"
    inputs_dir.mkdir(parents=True)
    ref_dir.mkdir(parents=True)

    def _entry(name: str, value_id: int, array: np.ndarray, rel_path: str) -> dict[str, object]:
        codec.write_array(case_dir / rel_path, np.ascontiguousarray(array))
        return {
            "name": name,
            "value_id": value_id,
            "payload": rel_path,
            "dtype": "float32",
            "shape": list(array.shape),
            "stride": [s // array.itemsize for s in array.strides],
            "storage_offset": 0,
            "numel": int(array.size),
            "nbytes": int(array.nbytes),
        }

    def _value(value_id: int, array: np.ndarray) -> dict[str, object]:
        return {
            "id": value_id,
            "dtype": "float32",
            "shape": list(array.shape),
            "stride": [s // array.itemsize for s in array.strides],
            "storage_offset": 0,
            "numel": int(array.size),
            "nbytes": int(array.nbytes),
        }

    manifest = {
        "format": "inferref-testcase",
        "format_version": "0.2",
        "name": "synthetic-rope-alias",
        "origin": {"generator": "test_docs_drift_guardrails", "seed": 0},
        "reproducible": True,
        "inputs": [
            _entry("cos", 1, cos, "inputs/cos.irtensor"),
            _entry("sin", 2, sin, "inputs/sin.irtensor"),
            _entry("query", 3, query, "inputs/query.irtensor"),
            _entry("key", 4, key, "inputs/key.irtensor"),
        ],
        "outputs": [
            _entry("q_embed", 5, q_embed, "reference/q_embed.irtensor"),
            _entry("k_embed", 6, k_embed, "reference/k_embed.irtensor"),
        ],
        "nodes": [
            {
                "id": 1,
                "op": "aten.unsqueeze.default",
                "inputs": [1],
                "outputs": [5],
                "effects": {"aliases": [{"input_value_id": 1, "output_value_id": 5}]},
            }
        ],
        "values": [
            _value(1, cos),
            _value(2, sin),
            _value(3, query),
            _value(4, key),
            _value(5, q_embed),
            _value(6, k_embed),
        ],
        "contracts": ["rope/rotate-half/v1"],
        "requirements": {
            "dtypes": ["float32"],
            "max_rank": 4,
            "features": ["alias_effects", "multiple_outputs"],
            "contracts": ["rope/rotate-half/v1"],
        },
    }
    (case_dir / "testcase.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return case_dir


def test_cli_reference_covers_all_long_flags_and_compare_synopsis() -> None:
    cli_doc = CLI_DOC_PATH.read_text(encoding="utf-8")
    errors = _check_cli_doc_parity(cli_doc, _all_long_cli_flags())
    assert errors == [], "\n".join(errors)


def test_cli_doc_parity_fails_on_missing_flag_or_compare_synopsis() -> None:
    flags = {"--json", "--json-summary", "--testcase"}
    missing_flag_errors = _check_cli_doc_parity(
        "- `inferref compare <ref> <actual> [--json]`\n", flags
    )
    assert any("--json-summary" in err for err in missing_flag_errors)
    assert any("--testcase" in err for err in missing_flag_errors)

    missing_compare_errors = _check_cli_doc_parity(
        "- `inferref doctor [--json] [--json-summary] [--testcase]`\n", flags
    )
    assert any("inferref compare" in err for err in missing_compare_errors)


def test_active_docs_cover_all_inferref_env_vars() -> None:
    active_doc_text = _combined_active_doc_text(REPO_ROOT)
    discovered = _discover_env_vars(REPO_ROOT)
    assert "INFERREF_BATCH_MANIFEST" in discovered
    assert "INFERREF_BATCH_OUTPUT" in discovered
    errors = _check_env_var_doc_parity(active_doc_text, discovered)
    assert errors == [], "\n".join(errors)


def test_env_var_doc_parity_fails_on_omitted_var_and_respects_allowlist() -> None:
    discovered = {"INFERREF_BATCH_MANIFEST", "INFERREF_INTERNAL_ONLY"}
    errors = _check_env_var_doc_parity("Only INFERREF_BATCH_MANIFEST is here.", discovered)
    assert errors == [
        "INFERREF_* environment variable missing from active docs: INFERREF_INTERNAL_ONLY"
    ]
    allowlisted_errors = _check_env_var_doc_parity(
        "Only INFERREF_BATCH_MANIFEST is here.",
        discovered,
        allowlist={"INFERREF_INTERNAL_ONLY": "internal test-only fixture knob"},
    )
    assert allowlisted_errors == []


def test_active_docs_cover_all_cmake_options() -> None:
    cmake_options = _discover_cmake_options(CMAKE_PATH.read_text(encoding="utf-8"))
    assert cmake_options == {
        "INFERREF_CPP_WERROR",
        "INFERREF_BUILD_EXAMPLES",
        "INFERREF_BUILD_TESTS",
        "INFERREF_INSTALL",
        "INFERREF_BUILD_SYCL",
    }
    errors = _check_cmake_option_doc_parity(_combined_active_doc_text(REPO_ROOT), cmake_options)
    assert errors == [], "\n".join(errors)


def test_cmake_option_doc_parity_fails_on_omitted_option() -> None:
    errors = _check_cmake_option_doc_parity(
        "Only INFERREF_CPP_WERROR is documented.",
        {"INFERREF_CPP_WERROR", "INFERREF_BUILD_SYCL"},
    )
    assert errors == ["CMake option missing from active docs: INFERREF_BUILD_SYCL"]


def test_workflows_section2_commands_pass_validation_and_adapter_smoke(tmp_path: Path) -> None:
    workflows_text = WORKFLOWS_DOC_PATH.read_text(encoding="utf-8")
    errors = _validate_workflow_section2(workflows_text, REPO_ROOT)
    assert errors == [], "\n".join(errors)

    # Confirm examples/mini_llama/run_trace.py defines --no-trace.
    run_trace_text = MINI_LLAMA_TRACE_SCRIPT_PATH.read_text(encoding="utf-8")
    assert '"--no-trace"' in run_trace_text

    # Confirm examples/mini_llama/model.py::apply_rotary_pos_emb uses cos, sin before q, k.
    model_tree = ast.parse(MINI_LLAMA_MODEL_PATH.read_text(encoding="utf-8"))
    rope_fn = next(
        node
        for node in model_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "apply_rotary_pos_emb"
    )
    first_loads: list[str] = []
    for stmt in rope_fn.body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                if node.id in {"cos", "sin", "q", "k"} and node.id not in first_loads:
                    first_loads.append(node.id)
    assert first_loads == ["cos", "sin", "q", "k"]

    # Smoke-test the documented alias adapter end-to-end (numpy-only, no torch).
    case_dir = _write_synthetic_rope_testcase(tmp_path / "rope-case")
    non_alias_adapter = REPO_ROOT / "examples" / "engine_sim" / "rope_numpy.adapter.json"
    unsupported_resp = run_engine(case_dir, non_alias_adapter, tmp_path / "runs-non-alias")
    assert unsupported_resp.data["status"] == "unsupported", unsupported_resp.to_dict()
    assert {"kind": "feature", "required": "alias_effects"} in unsupported_resp.data["unsupported"]

    adapter_path = REPO_ROOT / "examples" / "engine_sim" / "rope_numpy.alias.adapter.json"
    response = run_engine(case_dir, adapter_path, tmp_path / "runs")
    assert response.status == "pass", response.to_dict()


def test_workflows_section2_validator_catches_drifted_commands() -> None:
    drifted = """## 2. Extract a failing region from a trace and isolate it

```powershell
inferref trace examples/mini_llama/run_trace.py -o trace/ --semantic-analysis --json
```

```powershell
inferref agent extract trace/ --region <region> -o cases/<region> --input-names query,key,cos,sin --output-names q_embed,k_embed --contract rope/rotate-half/v1 --json
```

```powershell
inferref agent run cases/<region> --adapter examples/engine_sim/rope_numpy.adapter.json --runs-dir runs --json
```
"""
    errors = _validate_workflow_section2(drifted, REPO_ROOT)
    assert any("--capture-tensors all" in err for err in errors)
    assert any("--no-trace" in err for err in errors)
    assert any("cos,sin,query,key" in err for err in errors)
    assert any("rope_numpy.alias.adapter.json" in err for err in errors)
    assert any("alias_effects" in err for err in errors)


def test_extending_doc_uses_adapter_v03_and_valid_single_output_swiglu_contract() -> None:
    text = EXTENDING_DOC_PATH.read_text(encoding="utf-8")

    # Section 2: SwiGLU contract example must be valid and single-output (no multiple_outputs).
    sec2 = _extract_markdown_section(text, "2. Add an executable contract")
    py_blocks = re.findall(r"```python\n(.*?)```", sec2, flags=re.DOTALL)
    assert py_blocks, "docs/EXTENDING.md Section 2 missing Python contract example"
    namespace: dict[str, object] = {}
    exec(py_blocks[0], namespace)
    build_fn = namespace["build"]
    assert callable(build_fn)
    descriptors = build_fn()
    assert isinstance(descriptors, list) and len(descriptors) == 1
    descriptor = descriptors[0]
    assert "multiple_outputs" not in descriptor.get("features", [])
    parsed = build_contract(descriptor)
    assert parsed.id == "swiglu/fused/v1"

    # Section 3: Engine Adapter v0.3 with binary_paths, build hook, and v0.3 spec link.
    sec3 = _extract_markdown_section(text, "3. Add an engine adapter")
    json_blocks = re.findall(r"```json\n(.*?)```", sec3, flags=re.DOTALL)
    assert json_blocks, "docs/EXTENDING.md Section 3 missing JSON adapter example"
    adapter_doc = json.loads(json_blocks[0])
    assert adapter_doc["format_version"] == "0.3"
    assert "binary_paths" in adapter_doc
    assert "build" in adapter_doc and "argv" in adapter_doc["build"]
    assert "spec/InferRef_0.13_Alignment_2D_Adapter_v0.3.md" in sec3
