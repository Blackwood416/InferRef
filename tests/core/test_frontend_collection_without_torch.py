"""Regression tests for frontend test collection when PyTorch is absent.

Direct invocations such as ``pytest tests/frontend`` or
``pytest tests/frontend/test_hf_kv_cache.py`` load ``tests/frontend/conftest.py``
during ``pytest_load_initial_conftests``. Skipping at conftest import time
crashes pytest with exit code 1 and an unhandled ``Skipped`` traceback; instead,
the skip must be deferred to module collection so pytest exits cleanly with
``ExitCode.NO_TESTS_COLLECTED`` (5).
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

_RUN_PYTEST_WITHOUT_TORCH = """
import json
import sys
import pytest


class TorchBlocker:
    FORBIDDEN = ("torch", "torchvision", "functorch")

    def find_module(self, name, path=None):
        return self.find_spec(name, path)

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in self.FORBIDDEN:
            raise ImportError(f"torch is blocked for this test (tried to import {name!r})")
        return None


for name in list(sys.modules):
    if name.split(".")[0] in TorchBlocker.FORBIDDEN:
        del sys.modules[name]
sys.meta_path.insert(0, TorchBlocker())

args = json.loads(sys.argv[1])
raise SystemExit(int(pytest.main(args)))
"""


def _run_pytest_without_torch(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", _RUN_PYTEST_WITHOUT_TORCH, json.dumps(args)],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        check=False,
    )


@pytest.mark.parametrize(
    ("pytest_args", "expected_skip_fragment"),
    [
        (["tests/frontend", "-q"], "skipped"),
        (["tests/frontend/test_hf_kv_cache.py", "-q"], "1 skipped"),
        (["tests/frontend", "--collect-only"], "skipped"),
    ],
    ids=["directory", "single-file", "collect-only"],
)
def test_frontend_collection_skips_cleanly_without_torch(
    pytest_args: list[str], expected_skip_fragment: str
) -> None:
    result = _run_pytest_without_torch(pytest_args)
    combined = f"{result.stdout}\n{result.stderr}"

    assert result.returncode == int(pytest.ExitCode.NO_TESTS_COLLECTED), (
        f"expected exit code {int(pytest.ExitCode.NO_TESTS_COLLECTED)}, "
        f"got {result.returncode}\n--- stdout ---\n{result.stdout}\n"
        f"--- stderr ---\n{result.stderr}"
    )
    assert "Traceback (most recent call last):" not in combined
    assert "ERROR" not in result.stdout
    assert expected_skip_fragment in result.stdout


def test_mixed_frontend_and_core_run_collects_core_tests_without_torch() -> None:
    result = _run_pytest_without_torch(
        ["tests/frontend", "tests/core/test_paths.py", "-q"]
    )
    combined = f"{result.stdout}\n{result.stderr}"

    assert result.returncode == int(pytest.ExitCode.OK), (
        f"expected exit code 0, got {result.returncode}\n"
        f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}"
    )
    assert "Traceback (most recent call last):" not in combined
    assert "ERROR" not in result.stdout
    assert "passed" in result.stdout
    assert "skipped" in result.stdout


def test_frontend_conftest_returns_none_when_torch_is_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conftest_path = REPO_ROOT / "tests" / "frontend" / "conftest.py"
    spec = importlib.util.spec_from_file_location(
        "_test_frontend_conftest", conftest_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    assert (
        module.pytest_pycollect_makemodule(
            REPO_ROOT / "tests" / "frontend" / "test_hf_kv_cache.py",
            parent=None,
        )
        is None
    )
