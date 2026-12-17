"""Host-owned CLI checker and sealed audit loader for the no_inferref arm."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from inferref.agent.evaluation import (
    AuditLog,
    EvaluationCase,
    _audit_line,
    _read_regular_file,
    execute_case,
)

CHECKER_TOOL = "inferref_cli_check"
CHECKER_OPERATION = "run_engine"
REJECTION_CODES = frozenset({"path_not_allowed", "budget_exhausted"})


def render_checker_script(
    *,
    kind: str,
    visible_case: dict[str, Any],
    max_engine_runs: int,
    package_parent: Path,
) -> str:
    config = {
        "kind": kind,
        "visible_case": visible_case,
        "max_engine_runs": max_engine_runs,
    }
    return (
        "#!/usr/bin/env python\n"
        '"""Host-owned checker for the no_inferref evaluation arm."""\n'
        "\n"
        "from __future__ import annotations\n"
        "\n"
        "import sys\n"
        "from pathlib import Path\n"
        "\n"
        f"_PACKAGE_PARENT = {str(package_parent)!r}\n"
        "if _PACKAGE_PARENT not in sys.path:\n"
        "    sys.path.insert(0, _PACKAGE_PARENT)\n"
        "\n"
        "from inferref.agent.ablation.checker import run_checker\n"
        "\n"
        f"_CONFIG = {config!r}\n"
        "\n"
        'if __name__ == "__main__":\n'
        "    raise SystemExit(\n"
        "        run_checker(\n"
        "            Path(__file__).resolve().parent,\n"
        '            kind=_CONFIG["kind"],\n'
        '            visible_case=_CONFIG["visible_case"],\n'
        '            max_engine_runs=_CONFIG["max_engine_runs"],\n'
        "            argv=sys.argv[1:],\n"
        "        )\n"
        "    )\n"
    )


def _record(
    status: str, engine_runs: int, diagnostic_codes: list[str]
) -> dict[str, Any]:
    return {
        "tool": CHECKER_TOOL,
        "operation": CHECKER_OPERATION,
        "status": status,
        "engine_runs": engine_runs,
        "diagnostic_codes": diagnostic_codes,
    }


def _parse_engine_argument(argv: list[str]) -> str | None:
    engine: str | None = None
    index = 0
    while index < len(argv):
        token = argv[index]
        if token == "--engine":
            if index + 1 >= len(argv):
                return None
            engine = argv[index + 1]
            index += 2
        elif token.startswith("--engine="):
            engine = token.split("=", 1)[1]
            index += 1
        else:
            return None
    return engine or None


def _read_prior_audit(path: Path) -> tuple[list[dict[str, Any]], list[bytes]]:
    if not path.exists():
        return [], []
    payload = _read_regular_file(path)
    payload.decode("utf-8", errors="strict")
    if not payload.strip():
        return [], []
    parsed: list[tuple[dict[str, Any], bytes]] = []
    for raw_line in payload.splitlines(keepends=True):
        if not raw_line.strip():
            continue
        item = json.loads(raw_line)
        if not isinstance(item, dict):
            raise ValueError("audit line must be an object")
        parsed.append((item, raw_line))
    if not parsed:
        raise ValueError("audit contains no records")
    footer, _ = parsed[-1]
    if footer.get("type") != "session_footer":
        raise ValueError("audit is missing its terminal session footer")
    records_with_bytes = parsed[:-1]
    if footer.get("record_count") != len(records_with_bytes):
        raise ValueError("audit footer record count mismatch")
    digest = hashlib.sha256()
    for _, raw_line in records_with_bytes:
        digest.update(raw_line)
    if footer.get("records_sha256") != digest.hexdigest():
        raise ValueError("audit footer digest mismatch")
    return (
        [item for item, _ in records_with_bytes],
        [raw_line for _, raw_line in records_with_bytes],
    )


def _write_sealed_audit(
    path: Path, prior_lines: list[bytes], record: dict[str, Any]
) -> None:
    lines = [*prior_lines, _audit_line(record)]
    footer = {
        "type": "session_footer",
        "record_count": len(lines),
        "records_sha256": hashlib.sha256(b"".join(lines)).hexdigest(),
    }
    payload = b"".join(lines) + _audit_line(footer)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _engine_is_allowed(trial_root: Path, engine_argument: str) -> Path | None:
    workspace = (trial_root / "workspace").resolve()
    candidate = Path(engine_argument)
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    resolved = candidate.resolve()
    if resolved == workspace or not resolved.is_relative_to(workspace):
        return None
    return resolved


def run_checker(
    trial_root: Path,
    *,
    kind: str,
    visible_case: dict[str, Any],
    max_engine_runs: int,
    argv: list[str] | None = None,
) -> int:
    """Execute one visible checker invocation and seal its audit record."""

    trial_root = Path(trial_root).resolve()
    audit_path = trial_root / "audit.jsonl"
    lock_path = audit_path.with_name(audit_path.name + ".lock")
    try:
        descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        print("ERROR: audit_invalid")
        return 3
    except OSError:
        print("ERROR: audit_invalid")
        return 3
    os.close(descriptor)
    try:
        return _run_checker_locked(
            trial_root,
            audit_path,
            kind=kind,
            visible_case=visible_case,
            max_engine_runs=max_engine_runs,
            argv=argv,
        )
    finally:
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass


def _run_checker_locked(
    trial_root: Path,
    audit_path: Path,
    *,
    kind: str,
    visible_case: dict[str, Any],
    max_engine_runs: int,
    argv: list[str] | None = None,
) -> int:
    try:
        prior_records, prior_lines = _read_prior_audit(audit_path)
    except (OSError, ValueError, UnicodeDecodeError):
        print("ERROR: audit_invalid")
        return 3
    previous_runs = 0
    if prior_records:
        value = prior_records[-1].get("engine_runs")
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            print("ERROR: audit_invalid")
            return 3
        previous_runs = value

    engine_argument = _parse_engine_argument(list(argv or []))
    engine_path = (
        None
        if engine_argument is None
        else _engine_is_allowed(trial_root, engine_argument)
    )
    if engine_path is None:
        record = _record("error", previous_runs, ["path_not_allowed"])
        _write_sealed_audit(audit_path, prior_lines, record)
        print("ERROR: path_not_allowed")
        return 3
    if previous_runs >= max_engine_runs:
        record = _record("error", previous_runs, ["budget_exhausted"])
        _write_sealed_audit(audit_path, prior_lines, record)
        print("BUDGET_EXHAUSTED")
        return 2

    new_runs = previous_runs + 1
    try:
        case = EvaluationCase.from_dict(
            visible_case, where="visible", kind=kind
        )
        with tempfile.TemporaryDirectory(prefix="inferref-checker-") as run_dir:
            outcome = execute_case(
                case,
                engine=engine_path,
                runs_root=Path(run_dir),
                kind=kind,
            )
            outcome_status = outcome.get("status")
    except Exception:
        outcome_status = "execution_error"
    if outcome_status == "pass":
        record = _record("ok", new_runs, [])
        line, exit_code = "PASS", 0
    elif outcome_status == "mismatch":
        record = _record("fail", new_runs, [])
        line, exit_code = "FAIL", 1
    else:
        reason = str(outcome_status or "execution_error")
        record = _record("error", new_runs, [reason])
        line, exit_code = f"ERROR: {reason}", 3
    _write_sealed_audit(audit_path, prior_lines, record)
    print(line)
    return exit_code


def _validate_checker_record(
    record: dict[str, Any],
    *,
    index: int,
    previous_runs: int,
    max_engine_runs: int,
) -> str | None:
    for key in ("tool", "operation", "status", "engine_runs", "diagnostic_codes"):
        if key not in record:
            return f"checker audit record {index} is missing {key}"
    if record.get("tool") != CHECKER_TOOL:
        return f"checker audit record {index} has an invalid tool"
    if record.get("operation") != CHECKER_OPERATION:
        return f"checker audit record {index} has an invalid operation"
    status = record.get("status")
    if status not in {"ok", "fail", "error"}:
        return f"checker audit record {index} has an invalid status"
    engine_runs = record.get("engine_runs")
    if (
        not isinstance(engine_runs, int)
        or isinstance(engine_runs, bool)
        or engine_runs < 0
    ):
        return f"checker audit record {index}.engine_runs must be a non-negative integer"
    if engine_runs > max_engine_runs:
        return f"checker audit record {index} exceeds max_engine_runs"
    codes = record.get("diagnostic_codes")
    if not isinstance(codes, list) or not all(
        isinstance(code, str) for code in codes
    ):
        return f"checker audit record {index}.diagnostic_codes must be a string list"
    delta = engine_runs - previous_runs
    if delta not in (0, 1):
        return f"checker audit engine_runs is not monotonic at record {index}"
    if delta == 0:
        if status != "error" or len(codes) != 1 or codes[0] not in REJECTION_CODES:
            return f"checker audit record {index} has invalid rejected-run semantics"
    else:
        if any(code in REJECTION_CODES for code in codes):
            return f"checker audit record {index} rejects an executed run"
        if status in {"ok", "fail"} and codes:
            return f"checker audit record {index} has unexpected diagnostics"
    return None


def load_checker_audit(path: Path, *, max_engine_runs: int) -> AuditLog:
    """Load and verify the no_inferref sealed checker audit stream."""

    try:
        payload = _read_regular_file(path)
    except OSError as exc:
        return AuditLog(error=f"checker audit is unavailable: {exc}")
    try:
        payload.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        return AuditLog(error=f"checker audit is not UTF-8: {exc}")
    parsed: list[tuple[dict[str, Any], bytes]] = []
    for line_number, raw_line in enumerate(payload.splitlines(keepends=True), start=1):
        if not raw_line.strip():
            continue
        try:
            item = json.loads(raw_line)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            return AuditLog(
                error=f"checker audit line {line_number} is invalid JSON: {exc}"
            )
        if not isinstance(item, dict):
            return AuditLog(
                error=f"checker audit line {line_number} must be an object"
            )
        parsed.append((item, raw_line))
    if not parsed:
        return AuditLog(error="checker audit contains no records")
    footer, _ = parsed[-1]
    if footer.get("type") != "session_footer":
        return AuditLog(error="checker audit is missing its terminal session footer")
    records_with_bytes = parsed[:-1]
    records = tuple(item for item, _ in records_with_bytes)
    expected_count = footer.get("record_count")
    if (
        not isinstance(expected_count, int)
        or isinstance(expected_count, bool)
        or expected_count != len(records)
    ):
        return AuditLog(records=records, error="checker audit footer record count mismatch")
    expected_digest = footer.get("records_sha256")
    digest = hashlib.sha256()
    for _, raw_line in records_with_bytes:
        digest.update(raw_line)
    if not isinstance(expected_digest, str) or expected_digest != digest.hexdigest():
        return AuditLog(records=records, error="checker audit footer digest mismatch")
    previous_runs = 0
    for index, record in enumerate(records, start=1):
        error = _validate_checker_record(
            record,
            index=index,
            previous_runs=previous_runs,
            max_engine_runs=max_engine_runs,
        )
        if error is not None:
            return AuditLog(records=records, error=error, footer=footer)
        previous_runs = record["engine_runs"]
    return AuditLog(records=records, valid=True, footer=footer)
