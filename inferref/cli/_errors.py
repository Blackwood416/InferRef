"""Shared CLI exit codes and unified error output helpers."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_USAGE = 2


def wants_json(args: argparse.Namespace | None) -> bool:
    """Return True when the parsed CLI arguments request JSON output."""
    if args is None:
        return False
    return bool(getattr(args, "json", False) or getattr(args, "json_summary", False))


def emit_cli_error(
    message: str,
    *,
    args: argparse.Namespace | None = None,
    as_json: bool | None = None,
    exc_type: str | None = None,
    code: str | None = None,
    fmt: str | None = None,
    exit_code: int = EXIT_USAGE,
) -> int:
    """Emit a CLI error to stdout (JSON mode) or stderr (text mode) and return ``exit_code``."""
    json_mode = wants_json(args) if as_json is None else as_json
    if json_mode:
        error_obj: dict[str, Any] = {}
        if code is not None:
            error_obj["code"] = code
        if exc_type is not None:
            error_obj["type"] = exc_type
        elif code is None:
            error_obj["type"] = "UsageError" if exit_code == EXIT_USAGE else "CLIError"
        error_obj["message"] = message
        payload: dict[str, Any] = {}
        if fmt is not None:
            payload["format"] = fmt
        payload["status"] = "error"
        payload["error"] = error_obj
        print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    else:
        print(f"error: {message}", file=sys.stderr)
    return exit_code
