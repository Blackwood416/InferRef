"""Fixtures for the PyTorch frontend suite.

Everything under ``tests/frontend/`` needs the ``torch`` extra. Collection is
skipped rather than failed when it is absent, so both ``pytest tests/`` and
direct runs like ``pytest tests/frontend`` work in a core-only environment.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_TORCH_SKIP_REASON = "frontend tests need the torch extra"


def _torch_available() -> bool:
    try:
        return importlib.util.find_spec("torch") is not None
    except ImportError:
        return False


class _TorchRequiredModule(pytest.Module):
    """Skip frontend test modules during collection when torch is absent."""

    def collect(self):
        pytest.skip(_TORCH_SKIP_REASON, allow_module_level=True)


def pytest_pycollect_makemodule(module_path: Path, parent: pytest.Collector):
    if not _torch_available():
        return _TorchRequiredModule.from_parent(parent, path=module_path)
    return None


@pytest.fixture
def mini_llama():
    """A small deterministic Llama-style block (RMSNorm + RoPE + GQA + SwiGLU)."""
    from examples.mini_llama.model import build_model

    return build_model(seed=0)


@pytest.fixture
def mini_llama_input(mini_llama):
    """Deterministic hidden states for one prefill step."""
    from examples.mini_llama.model import build_inputs

    return build_inputs(mini_llama, batch=1, seq_len=8, seed=1)
