"""Arm resolution, repeat options and prompt helpers for evaluation v0.3."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

ARMS = ("inferref_full", "inferref_status_only", "no_inferref")
NO_INFERREF_ARM = "no_inferref"
DIAGNOSTIC_MODES = frozenset({"full", "status_only"})
DEFAULT_DIAGNOSTIC_MODE = "full"
ARM_DIAGNOSTIC_MODES = {
    "inferref_full": "full",
    "inferref_status_only": "status_only",
}
ARM_BY_DIAGNOSTIC_MODE = {
    "full": "inferref_full",
    "status_only": "inferref_status_only",
}


def _normalize_arm_values(arms: Sequence[str] | str) -> tuple[str, ...]:
    if isinstance(arms, str):
        raw = [item.strip() for item in arms.split(",") if item.strip()]
    else:
        raw = []
        for item in arms:
            if not isinstance(item, str):
                raise ValueError("invalid_arm_selection: arm values must be strings")
            raw.extend(part.strip() for part in item.split(",") if part.strip())
    if not raw:
        raise ValueError("invalid_arm_selection: at least one arm is required")
    deduplicated = tuple(dict.fromkeys(raw))
    unknown = [arm for arm in deduplicated if arm not in ARMS]
    if unknown:
        raise ValueError(
            "invalid_arm_selection: unknown arm(s): " + ", ".join(unknown)
        )
    return deduplicated


def resolve_arms(
    arms: Sequence[str] | str | None = None,
    diagnostic_mode: str | None = None,
) -> tuple[tuple[str, ...], str]:
    """Resolve the requested arms and report diagnostic mode fail-closed."""

    if diagnostic_mode is not None and diagnostic_mode not in DIAGNOSTIC_MODES:
        raise ValueError(
            "diagnostic_mode must be one of: "
            + ", ".join(sorted(DIAGNOSTIC_MODES))
        )
    normalized = None if arms is None else _normalize_arm_values(arms)
    if normalized is None:
        mode = diagnostic_mode or DEFAULT_DIAGNOSTIC_MODE
        return (ARM_BY_DIAGNOSTIC_MODE[mode],), mode
    if diagnostic_mode is not None:
        expected = ARM_BY_DIAGNOSTIC_MODE[diagnostic_mode]
        if normalized != (expected,):
            raise ValueError(
                f"invalid_arm_selection: diagnostic_mode {diagnostic_mode!r} "
                f"does not agree with arms {list(normalized)!r}"
            )
        report_mode = diagnostic_mode
    elif normalized == ("inferref_status_only",):
        report_mode = "status_only"
    else:
        report_mode = DEFAULT_DIAGNOSTIC_MODE
    return normalized, report_mode


def arm_diagnostic_mode(arm: str) -> str | None:
    if arm not in ARMS:
        raise ValueError(f"invalid_arm_selection: unknown arm {arm!r}")
    return ARM_DIAGNOSTIC_MODES.get(arm)


def validate_repeat_options(repeats: int, randomize_order: bool) -> None:
    if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats < 1:
        raise ValueError("repeats must be an integer >= 1")
    if not isinstance(randomize_order, bool):
        raise ValueError("randomize_order must be a boolean")


def no_inferref_prompt(benchmark: Any, trial_root: Path) -> str:
    """Build the fixed no_inferref prompt with absolute resolved trial paths."""

    task = (benchmark.directory / benchmark.task).read_text(encoding="utf-8")
    root = Path(trial_root).resolve()
    checker = root / "check.py"
    engine = root / "workspace" / benchmark.editable_paths[0]
    preamble = (
        "You are running the no_inferref ablation arm. "
        "No InferRef MCP tools are available.\n"
        "Edit only engine.py. To test your current engine, run:\n"
        f"    python {checker} --engine {engine}\n"
        "The checker prints PASS or FAIL and enforces the engine-run budget."
    )
    return f"{task.rstrip()}\n\n{preamble}\n"
