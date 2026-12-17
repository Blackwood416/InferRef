"""Opt-in adapter build helper for Engine Adapter v0.3.

The helper only runs when a caller explicitly asks for a rebuild (for example
``inferref_verify_patch`` with ``rebuild=True``). ``execute_adapter``,
``run_engine``, ``run_scenario`` and ``alignment_run`` never import or call it.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from inferref.agent.process_policy import (
    assign_windows_kill_job,
    close_windows_job,
    resume_windows_process,
    terminate_process_tree,
    windows_process_creationflags,
)
from inferref.agent.protocol import EngineAdapter

_READ_CHUNK_CHARS = 4096
_TRUNCATION_SUFFIX = "\n... build output truncated at {limit} character(s) ...\n"


def _positive_timeout(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where} must be a positive finite number")
    timeout = float(value)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(f"{where} must be a positive finite number")
    return timeout


def _build_result(
    *,
    status: str,
    exit_code: int | None,
    stdout: str = "",
    stderr: str = "",
    argv: tuple[str, ...] | list[str] = (),
    cwd: str | None = None,
    timeout_s: float | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "exit_code": exit_code,
        "stdout": stdout,
        "stderr": stderr,
        "argv": list(argv),
        "cwd": cwd,
        "timeout_s": timeout_s,
        "error": error,
    }


def _consume_bounded(
    stream: Any,
    limit: int,
    result: list[tuple[str, bool]],
) -> None:
    kept = 0
    parts: list[str] = []
    truncated = False
    try:
        while True:
            chunk = stream.read(_READ_CHUNK_CHARS)
            if not chunk:
                break
            if kept < limit:
                accepted = chunk[: limit - kept]
                if accepted:
                    parts.append(accepted)
                    kept += len(accepted)
                if len(accepted) < len(chunk):
                    truncated = True
            else:
                truncated = True
    finally:
        try:
            stream.close()
        except OSError:
            pass
        result.append(("".join(parts), truncated))


def _render_bounded(text: str, truncated: bool, limit: int) -> str:
    if not truncated and len(text) <= limit:
        return text
    suffix = _TRUNCATION_SUFFIX.format(limit=limit)
    if limit <= len(suffix):
        return text[:limit]
    return text[: limit - len(suffix)] + suffix


def run_adapter_build(
    adapter: EngineAdapter,
    *,
    policy: Any = None,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    """Run one adapter's declared ``build`` command with ``shell=False``.

    ``argv`` and ``cwd`` expand ``{python}`` and ``{adapter_dir}`` only. The
    build working directory defaults to the adapter directory and must exist;
    when a path policy callback (or ``MCPPathPolicy``-like object) is supplied
    it validates the resolved directory as a write path before launch. Output
    is bounded to ``adapter.max_output_chars`` characters per stream, and any
    failure returns a structured result instead of launching the engine.
    """

    build = adapter.build
    if build is None:
        return _build_result(
            status="error",
            exit_code=None,
            cwd=str(adapter.directory),
            error="adapter does not declare a build",
        )
    try:
        if timeout_s is not None:
            effective_timeout = _positive_timeout(timeout_s, "build timeout_s")
        elif build.get("timeout_s") is not None:
            effective_timeout = _positive_timeout(
                build["timeout_s"], "adapter build.timeout_s"
            )
        else:
            effective_timeout = _positive_timeout(
                adapter.timeout_seconds, "adapter timeout_seconds"
            )
    except ValueError as exc:
        return _build_result(status="error", exit_code=None, error=str(exc))

    replacements = {
        "python": str(Path(sys.executable).absolute()),
        "adapter_dir": str(adapter.directory),
    }
    try:
        raw_argv = build.get("argv")
        if (
            not isinstance(raw_argv, (list, tuple))
            or not raw_argv
            or not all(isinstance(item, str) and item for item in raw_argv)
        ):
            raise ValueError("adapter build.argv must be a non-empty string array")
        argv = tuple(item.format_map(replacements) for item in raw_argv)
        raw_cwd = build.get("cwd")
        if raw_cwd is None:
            cwd_text = str(adapter.directory)
        else:
            if not isinstance(raw_cwd, str) or not raw_cwd:
                raise ValueError("adapter build.cwd must be a string or null")
            cwd_text = raw_cwd.format_map(replacements)
    except (KeyError, IndexError, ValueError) as exc:
        return _build_result(
            status="error",
            exit_code=None,
            timeout_s=effective_timeout,
            error=f"invalid adapter build configuration: {exc}",
        )

    cwd_candidate = Path(cwd_text)
    relative_cwd = not cwd_candidate.is_absolute()
    if relative_cwd:
        cwd_candidate = adapter.directory / cwd_candidate
    try:
        cwd = cwd_candidate.resolve()
    except OSError as exc:
        return _build_result(
            status="error",
            exit_code=None,
            argv=argv,
            cwd=str(cwd_candidate),
            timeout_s=effective_timeout,
            error=f"cannot resolve build cwd: {exc}",
        )
    if relative_cwd and not cwd.is_relative_to(adapter.directory.resolve()):
        return _build_result(
            status="error",
            exit_code=None,
            argv=argv,
            cwd=str(cwd),
            timeout_s=effective_timeout,
            error=f"build cwd escapes the adapter directory: {cwd}",
        )
    if policy is not None:
        try:
            if hasattr(policy, "write") and callable(policy.write):
                validated = policy.write(cwd, kind="adapter build cwd")
            elif callable(policy):
                validated = policy(cwd, "adapter build cwd")
            else:
                raise ValueError("build policy must be callable or provide write(path)")
            cwd = Path(validated).resolve()
        except Exception as exc:
            return _build_result(
                status="error",
                exit_code=None,
                argv=argv,
                cwd=str(cwd),
                timeout_s=effective_timeout,
                error=f"build cwd rejected by path policy: {exc}",
            )
    if not cwd.is_dir():
        return _build_result(
            status="error",
            exit_code=None,
            argv=argv,
            cwd=str(cwd),
            timeout_s=effective_timeout,
            error=f"build cwd does not exist: {cwd}",
        )

    limit = int(adapter.max_output_chars)
    if limit < 1:
        limit = 65_536
    environment = os.environ.copy()
    process: subprocess.Popen[str] | None = None
    windows_job: int | None = None
    stdout_result: list[tuple[str, bool]] = []
    stderr_result: list[tuple[str, bool]] = []
    try:
        options: dict[str, Any] = (
            {"creationflags": windows_process_creationflags()}
            if os.name == "nt"
            else {"start_new_session": True}
        )
        process = subprocess.Popen(
            argv,
            cwd=cwd,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
            text=True,
            encoding="utf-8",
            errors="replace",
            **options,
        )
        if os.name == "nt":
            windows_job = assign_windows_kill_job(process)
            resume_windows_process(process)
        stdout_thread = threading.Thread(
            target=_consume_bounded,
            args=(process.stdout, limit, stdout_result),
            daemon=True,
        )
        stderr_thread = threading.Thread(
            target=_consume_bounded,
            args=(process.stderr, limit, stderr_result),
            daemon=True,
        )
        stdout_thread.start()
        stderr_thread.start()
        timed_out = False
        try:
            exit_code: int | None = process.wait(timeout=effective_timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            if windows_job is not None:
                close_windows_job(windows_job)
                windows_job = None
            terminate_process_tree(process)
            exit_code = process.returncode
        if windows_job is not None:
            close_windows_job(windows_job)
            windows_job = None
        stdout_thread.join(timeout=5)
        stderr_thread.join(timeout=5)
        stdout_text, stdout_cut = (
            stdout_result[0] if stdout_result else ("", False)
        )
        stderr_text, stderr_cut = (
            stderr_result[0] if stderr_result else ("", False)
        )
        stdout_text = _render_bounded(stdout_text, stdout_cut, limit)
        stderr_text = _render_bounded(stderr_text, stderr_cut, limit)
        if timed_out:
            return _build_result(
                status="timeout",
                exit_code=None,
                stdout=stdout_text,
                stderr=stderr_text,
                argv=argv,
                cwd=str(cwd),
                timeout_s=effective_timeout,
                error=f"build timed out after {effective_timeout} seconds",
            )
        if exit_code != 0:
            return _build_result(
                status="failed",
                exit_code=exit_code,
                stdout=stdout_text,
                stderr=stderr_text,
                argv=argv,
                cwd=str(cwd),
                timeout_s=effective_timeout,
                error=f"build exited with code {exit_code}",
            )
        return _build_result(
            status="ok",
            exit_code=0,
            stdout=stdout_text,
            stderr=stderr_text,
            argv=argv,
            cwd=str(cwd),
            timeout_s=effective_timeout,
            error=None,
        )
    except OSError as exc:
        if windows_job is not None:
            close_windows_job(windows_job)
        if process is not None and process.poll() is None:
            terminate_process_tree(process)
        return _build_result(
            status="error",
            exit_code=None,
            stderr=str(exc),
            argv=argv,
            cwd=str(cwd),
            timeout_s=effective_timeout,
            error=str(exc),
        )


__all__ = ["run_adapter_build"]
