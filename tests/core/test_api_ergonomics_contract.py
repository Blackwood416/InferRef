"""Contract tests for PEP 561 typing, public exports, and InferRefError hierarchy."""

from __future__ import annotations

import ast
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

import inferref
from inferref import InferRefError

REPO_ROOT = Path(__file__).resolve().parents[2]
INFERREF_ROOT = REPO_ROOT / "inferref"

LAZY_SUBPACKAGES = (
    "inferref/__init__.py",
    "inferref/agent/__init__.py",
    "inferref/frontend/mlx/__init__.py",
    "inferref/quantization/__init__.py",
    "inferref/quantization/importers/__init__.py",
    "inferref/scenario/__init__.py",
)


def _parse(relpath: str) -> ast.Module:
    return ast.parse((REPO_ROOT / relpath).read_text(encoding="utf-8"))


def _extract_all(tree: ast.Module) -> list[str]:
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    if isinstance(node.value, (ast.List, ast.Tuple)):
                        return [
                            elt.value
                            for elt in node.value.elts
                            if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                        ]
    raise AssertionError("__all__ not found")


def _extract_top_level_defined_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                names.add(alias.asname or alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[0])
    return names


def _extract_type_checking_imports(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING":
            for stmt in node.body:
                if isinstance(stmt, ast.ImportFrom):
                    for alias in stmt.names:
                        names.add(alias.asname or alias.name)
                elif isinstance(stmt, ast.Import):
                    for alias in stmt.names:
                        names.add(alias.asname or alias.name.split(".")[0])
    return names


@pytest.mark.parametrize("relpath", LAZY_SUBPACKAGES)
def test_lazy_subpackages_have_type_checking_stubs_and_typed_getattr(relpath: str) -> None:
    tree = _parse(relpath)
    all_names = set(_extract_all(tree))
    eager_names = _extract_top_level_defined_names(tree)
    lazy_names = all_names - eager_names
    assert lazy_names, f"{relpath} should have lazy exports"

    tc_imports = _extract_type_checking_imports(tree)
    missing_stubs = sorted(lazy_names - tc_imports)
    assert not missing_stubs, f"{relpath} missing TYPE_CHECKING stubs for: {missing_stubs}"

    getattr_funcs = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "__getattr__"
    ]
    assert len(getattr_funcs) == 1, f"{relpath} must define __getattr__"
    fn = getattr_funcs[0]
    assert len(fn.args.args) == 1
    assert fn.args.args[0].annotation is not None
    assert ast.unparse(fn.args.args[0].annotation) == "str"
    assert fn.returns is not None
    assert ast.unparse(fn.returns) == "Any"


def test_top_level_trace_and_load_trace_signatures() -> None:
    init_tree = _parse("inferref/__init__.py")
    session_tree = _parse("inferref/frontend/pytorch/session.py")

    init_funcs = {
        node.name: node for node in init_tree.body if isinstance(node, ast.FunctionDef)
    }
    session_funcs = {
        node.name: node for node in session_tree.body if isinstance(node, ast.FunctionDef)
    }

    load_fn = init_funcs["load_trace"]
    assert load_fn.args.args[0].annotation is not None
    assert ast.unparse(load_fn.args.args[0].annotation) == "str | Path"
    assert load_fn.returns is not None
    assert ast.unparse(load_fn.returns) == "TracePackage"

    init_trace = init_funcs["trace"]
    sess_trace = session_funcs["trace"]
    assert [a.arg for a in init_trace.args.args] == [a.arg for a in sess_trace.args.args]
    assert [a.arg for a in init_trace.args.kwonlyargs] == [a.arg for a in sess_trace.args.kwonlyargs]
    assert init_trace.args.vararg is None
    assert init_trace.args.kwarg is None
    assert init_trace.returns is not None
    assert ast.unparse(init_trace.returns) == "TraceSession"


def test_quantization_reference_public_functions_are_fully_annotated() -> None:
    tree = _parse("inferref/quantization/reference.py")
    untyped: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            all_args = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
            if any(a.annotation is None for a in all_args) or node.returns is None:
                untyped.append(node.name)
    assert not untyped, f"Untyped public functions in quantization/reference.py: {untyped}"


@pytest.mark.parametrize(
    "module_name,optional_framework_symbols",
    [
        ("inferref", {"TraceSession"}),
        ("inferref.agent", set()),
        ("inferref.alignment", set()),
        ("inferref.contracts", set()),
        ("inferref.frontend", set()),
        ("inferref.frontend.mlx", {"compile_mlx_step_trace", "trace_mlx_lm_step"}),
        ("inferref.ir", set()),
        ("inferref.quantization", set()),
        ("inferref.quantization.importers", set()),
        ("inferref.scenario", set()),
        ("inferref.testcase", set()),
    ],
)
def test_updated_subpackage_all_exports_resolve(
    module_name: str, optional_framework_symbols: set[str]
) -> None:
    mod = importlib.import_module(module_name)
    assert hasattr(mod, "__all__"), f"{module_name} must define __all__"
    for name in mod.__all__:
        if name in optional_framework_symbols:
            continue
        value = getattr(mod, name)
        assert value is not None, f"{module_name}.{name} resolved to None"


def test_newly_reexported_workflow_helpers_present() -> None:
    import inferref.agent as agent_pkg
    import inferref.alignment as alignment_pkg
    import inferref.quantization as quant_pkg
    import inferref.testcase as testcase_pkg

    for name in ("generate_alignment_report", "verify_patch"):
        assert name in alignment_pkg.__all__
        assert callable(getattr(alignment_pkg, name))

    for name in (
        "alignment_init",
        "alignment_plan",
        "alignment_run",
        "alignment_status",
        "alignment_summary",
        "alignment_narrow",
        "alignment_note",
        "alignment_report",
        "verify_patch",
        "execute_adapter",
        "EvaluationBenchmark",
        "prepare_workspace",
    ):
        assert name in agent_pkg.__all__
        assert getattr(agent_pkg, name) is not None

    for name in ("switch_linear_mlx_reference", "read_safetensors"):
        assert name in quant_pkg.__all__
        assert callable(getattr(quant_pkg, name))

    assert "derive_requirements" in testcase_pkg.__all__
    assert callable(testcase_pkg.derive_requirements)


def test_all_custom_exceptions_inherit_from_inferref_error_and_are_exported() -> None:
    discovered: list[tuple[Path, str]] = []
    for py_path in sorted(INFERREF_ROOT.rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                bases = [ast.unparse(b) for b in node.bases]
                if any("Error" in b or "Exception" in b for b in bases) or node.name.endswith("Error"):
                    discovered.append((py_path, node.name))

    assert len(discovered) >= 30
    for py_path, cls_name in discovered:
        if cls_name == "InferRefError":
            assert cls_name in inferref.__all__
            continue
        rel_mod = ".".join(py_path.relative_to(REPO_ROOT).with_suffix("").parts)
        if rel_mod.endswith(".__init__"):
            rel_mod = rel_mod[: -len(".__init__")]
        mod = importlib.import_module(rel_mod)
        exc_cls = getattr(mod, cls_name)
        assert issubclass(exc_cls, InferRefError), f"{rel_mod}.{cls_name} must subclass InferRefError"

        parent_init = py_path.parent / "__init__.py"
        parent_all = _extract_all(ast.parse(parent_init.read_text(encoding="utf-8")))
        assert cls_name in parent_all, f"{cls_name} missing from {parent_init} __all__"

    # Verify multiple-inheritance backward compatibility on key exceptions
    from inferref.alignment import AlignmentExistsError, AlignmentStoreError
    from inferref.frontend import HierarchicalTraceError as FrontendHierarchicalError
    from inferref.frontend.mlx import HierarchicalTraceError as MlxPkgHierarchicalError
    from inferref.frontend.mlx.hierarchical import (
        HierarchicalTraceError as MlxHierarchicalError,
    )
    from inferref.testcase import ExtractionError

    assert issubclass(AlignmentExistsError, InferRefError)
    assert issubclass(AlignmentExistsError, AlignmentStoreError)
    assert issubclass(AlignmentExistsError, FileExistsError)
    assert issubclass(AlignmentExistsError, ValueError)
    assert issubclass(ExtractionError, InferRefError)
    assert issubclass(ExtractionError, RuntimeError)
    assert FrontendHierarchicalError is MlxPkgHierarchicalError
    assert FrontendHierarchicalError is MlxHierarchicalError

    # Verify pytorch hierarchical.py imports the unified class rather than redefining it
    pt_tree = _parse("inferref/frontend/pytorch/hierarchical.py")
    pt_classes = {
        node.name for node in pt_tree.body if isinstance(node, ast.ClassDef)
    }
    assert "HierarchicalTraceError" not in pt_classes


def test_core_import_isolation_without_optional_dependencies() -> None:
    code = """
import builtins
import sys

BLOCKED = ("torch", "mlx", "mcp", "pydantic")
real_import = builtins.__import__

def guarded_import(name, *args, **kwargs):
    top = name.split(".")[0]
    if top in BLOCKED:
        raise ImportError(f"blocked optional dependency: {name}")
    return real_import(name, *args, **kwargs)

builtins.__import__ = guarded_import

import inferref
import inferref.agent
import inferref.alignment
import inferref.contracts
import inferref.frontend
import inferref.frontend.mlx
import inferref.ir
import inferref.quantization
import inferref.scenario
import inferref.testcase
import inferref.agent.mcp_server
import inferref.agent.evaluation_mcp

assert issubclass(inferref.alignment.AlignmentExistsError, inferref.InferRefError)
assert inferref.frontend.HierarchicalTraceError is inferref.frontend.mlx.HierarchicalTraceError
assert callable(inferref.agent.alignment_run)
assert callable(inferref.agent.verify_patch)
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Isolation check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
