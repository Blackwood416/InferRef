"""Command line interface."""

from __future__ import annotations

import importlib
from typing import Any

__all__ = ["build_parser", "main"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        module = importlib.import_module("inferref.cli.main")
        globals()["build_parser"] = module.build_parser
        globals()["main"] = module.main
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
