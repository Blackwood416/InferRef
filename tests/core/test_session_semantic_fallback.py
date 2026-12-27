"""Unit tests for TraceSession._run_semantic_analysis fallback warning path."""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from typing import Any

import pytest

from inferref.ir.graph import Graph
from inferref.ir.manifest import Determinism, Manifest
from inferref.ir.package import TracePackage


def _load_trace_session_cls(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> Any:
    """Import TraceSession even in core-only environments where torch is absent."""
    torch_missing = importlib.util.find_spec("torch") is None
    before_pytorch_mods = {
        name for name in sys.modules if name.startswith("inferref.frontend.pytorch")
    }

    if torch_missing:
        torch_mod = types.ModuleType("torch")
        nn_mod = types.ModuleType("torch.nn")
        nn_mod.Module = type("Module", (), {})  # type: ignore[attr-defined]
        nn_modules_mod = types.ModuleType("torch.nn.modules")
        nn_module_mod = types.ModuleType("torch.nn.modules.module")
        nn_mod.modules = nn_modules_mod  # type: ignore[attr-defined]
        nn_modules_mod.module = nn_module_mod  # type: ignore[attr-defined]
        utils_mod = types.ModuleType("torch.utils")
        dispatch_mod = types.ModuleType("torch.utils._python_dispatch")
        dispatch_mod.TorchDispatchMode = type("TorchDispatchMode", (), {})  # type: ignore[attr-defined]
        mp_mod = types.ModuleType("torch.multiprocessing")
        reductions_mod = types.ModuleType("torch.multiprocessing.reductions")
        reductions_mod.StorageWeakRef = type("StorageWeakRef", (), {})  # type: ignore[attr-defined]
        torch_mod.nn = nn_mod  # type: ignore[attr-defined]
        torch_mod.utils = utils_mod  # type: ignore[attr-defined]
        torch_mod.multiprocessing = mp_mod  # type: ignore[attr-defined]
        torch_mod.Tensor = type("Tensor", (), {})  # type: ignore[attr-defined]

        for name, mod in (
            ("torch", torch_mod),
            ("torch.nn", nn_mod),
            ("torch.nn.modules", nn_modules_mod),
            ("torch.nn.modules.module", nn_module_mod),
            ("torch.utils", utils_mod),
            ("torch.utils._python_dispatch", dispatch_mod),
            ("torch.multiprocessing", mp_mod),
            ("torch.multiprocessing.reductions", reductions_mod),
        ):
            monkeypatch.setitem(sys.modules, name, mod)

        def _cleanup_stubbed_frontend_modules() -> None:
            for mod_name in list(sys.modules):
                if (
                    mod_name.startswith("inferref.frontend.pytorch")
                    and mod_name not in before_pytorch_mods
                ):
                    sys.modules.pop(mod_name, None)

        request.addfinalizer(_cleanup_stubbed_frontend_modules)

    session_mod = importlib.import_module("inferref.frontend.pytorch.session")
    return session_mod.TraceSession


def test_run_semantic_analysis_fallback_records_manifest_warning(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    """Detector failures degrade to a Determinism warning without FrozenInstanceError."""
    trace_session_cls = _load_trace_session_cls(monkeypatch, request)

    import inferref.semantic as semantic_mod

    def _boom(_package: TracePackage) -> list[Any]:
        raise RuntimeError("detector exploded")

    monkeypatch.setattr(semantic_mod, "detect", _boom)

    package = TracePackage(
        manifest=Manifest(
            determinism=Determinism(warnings=("pre-existing warning",)),
        ),
        graph=Graph(),
    )

    dummy_session = object.__new__(trace_session_cls)
    trace_session_cls._run_semantic_analysis(dummy_session, package)

    assert len(package.manifest.determinism.warnings) == 2
    assert package.manifest.determinism.warnings[0] == "pre-existing warning"
    assert "semantic analysis failed (RuntimeError: detector exploded)" in (
        package.manifest.determinism.warnings[1]
    )
    assert "the physical trace is unaffected" in package.manifest.determinism.warnings[1]
