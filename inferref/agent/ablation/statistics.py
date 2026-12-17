"""Aggregated ablation statistics for evaluation v0.3."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def _round6(value: float) -> float:
    return round(float(value), 6)


def percentile_stats(values: Sequence[float]) -> dict[str, float | None]:
    """Median and interquartile range using linear interpolation."""

    if not values:
        return {"median": None, "q1": None, "q3": None}
    array = np.asarray(values, dtype=np.float64)
    q1, median, q3 = np.percentile(array, [25.0, 50.0, 75.0], method="linear")
    return {
        "median": _round6(median),
        "q1": _round6(q1),
        "q3": _round6(q3),
    }


def _trial_engine_runs(result: Mapping[str, Any]) -> int:
    records = result.get("tool_audit") or []
    runs = 0
    for item in records:
        if not isinstance(item, Mapping):
            continue
        value = item.get("engine_runs")
        if isinstance(value, int) and not isinstance(value, bool):
            runs = max(runs, value)
    if not records:
        visible = result.get("visible")
        if isinstance(visible, Mapping):
            value = visible.get("runs")
            if isinstance(value, int) and not isinstance(value, bool):
                runs = max(runs, value)
    return runs


def _trial_wall_seconds(result: Mapping[str, Any]) -> float:
    process = result.get("process")
    if not isinstance(process, Mapping):
        return 0.0
    duration = process.get("duration_ms")
    if isinstance(duration, (int, float)) and not isinstance(duration, bool):
        return float(duration) / 1000.0
    return 0.0


def _token_usage(
    result: Mapping[str, Any],
) -> tuple[float | None, float | None, float | None]:
    process = result.get("process")
    usage = process.get("usage") if isinstance(process, Mapping) else None
    if not isinstance(usage, Mapping):
        usage = {}
    inputs: list[float] = []
    outputs: list[float] = []
    totals: list[float] = []
    for key, value in usage.items():
        if (
            not isinstance(key, str)
            or not isinstance(value, (int, float))
            or isinstance(value, bool)
        ):
            continue
        name = key.lower().replace("-", "_").split(".")[-1]
        if name in {"input_tokens", "prompt_tokens"}:
            inputs.append(float(value))
        elif name in {"output_tokens", "completion_tokens"}:
            outputs.append(float(value))
        elif name == "total_tokens":
            totals.append(float(value))
    input_value = max(inputs) if inputs else None
    output_value = max(outputs) if outputs else None
    if totals:
        total_value = max(totals)
    elif input_value is not None and output_value is not None:
        total_value = input_value + output_value
    else:
        total_value = None
    return input_value, output_value, total_value


def _token_stats(values: Sequence[float | None]) -> dict[str, float | None]:
    present = [value for value in values if value is not None]
    return percentile_stats(present)


def aggregate_trials(
    benchmark_id: str,
    agents: Sequence[str],
    arms: Sequence[str],
    results: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    aggregates: list[dict[str, Any]] = []
    for agent in agents:
        for arm in arms:
            cell = [
                result
                for result in results
                if result.get("agent") == agent and result.get("arm") == arm
            ]
            cell.sort(
                key=lambda item: (
                    item.get("trial_index", 0),
                    item.get("randomized_position", 0),
                )
            )
            trials = len(cell)
            passed = sum(1 for result in cell if result.get("status") == "pass")
            engine_values = [_trial_engine_runs(result) for result in cell]
            wall_values = [_trial_wall_seconds(result) for result in cell]
            token_triples = [_token_usage(result) for result in cell]
            reported_triples = [
                triple
                for triple in token_triples
                if any(value is not None for value in triple)
            ]
            if reported_triples:
                tokens: dict[str, Any] | None = {
                    "reported_trials": len(reported_triples),
                    "input": _token_stats(
                        [triple[0] for triple in reported_triples]
                    ),
                    "output": _token_stats(
                        [triple[1] for triple in reported_triples]
                    ),
                    "total": _token_stats(
                        [triple[2] for triple in reported_triples]
                    ),
                }
            else:
                tokens = None
            aggregates.append(
                {
                    "benchmark": benchmark_id,
                    "agent": agent,
                    "arm": arm,
                    "trials": trials,
                    "passed": passed,
                    "pass_rate": _round6(passed / trials) if trials else 0.0,
                    "engine_runs": percentile_stats(engine_values),
                    "wall_seconds": percentile_stats(wall_values),
                    "tokens": tokens,
                }
            )
    return aggregates
