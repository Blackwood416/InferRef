"""Verification helpers for the high-level ``verify_patch`` loop (0.13 M5.3).

These helpers are store-independent: they resolve the active failing boundary,
select its immediate upstream/downstream neighbors, and extract the structured
patch delta from Alignment evidence records and run records.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from inferref.alignment.boundaries import BoundaryInventory
from inferref.alignment.schema import AlignmentSnapshot, Evidence

_STATE_TO_STATUS = {
    "verified": "pass",
    "failing": "fail",
    "blocked": "error",
    "unsupported": "unsupported",
}
_FAILURE_LOCATION_KEYS = (
    "output",
    "index",
    "value_id",
    "producer_op_id",
    "execution_index",
)


def empty_failure_details() -> dict[str, Any]:
    """Return the canonical empty failure-detail mapping."""

    return {
        "output": None,
        "index": None,
        "max_abs_error": None,
        "value_id": None,
        "producer_op_id": None,
        "execution_index": None,
    }


def _canonical_or_known(
    snapshot: AlignmentSnapshot, inventory: BoundaryInventory, boundary_id: str
) -> str | None:
    boundary = inventory.resolve(boundary_id)
    if boundary is not None:
        return boundary.id
    if boundary_id in (snapshot.boundaries or {}) or boundary_id.startswith("step:"):
        return boundary_id
    return None


def _boundary_entry(
    boundaries: Mapping[str, Any], inventory: BoundaryInventory, resolved_id: str
) -> Any:
    if resolved_id in boundaries:
        return boundaries[resolved_id]
    for key, entry in boundaries.items():
        if inventory.resolve_id(key) == resolved_id:
            return entry
    return None


def resolve_active_failing_boundary(
    snapshot: AlignmentSnapshot, inventory: BoundaryInventory
) -> str | None:
    """Resolve the active failing boundary from narrowing or boundary state."""

    boundaries = snapshot.boundaries or {}

    def _failing_key(key: str) -> tuple[int, int, str]:
        if key.startswith("step:"):
            # Prefer the isolated spatial boundary over its coarse step parent.
            return (0 if "|" in key else 1, -len(key), key)
        return (2, 0, key)

    failing = sorted(
        (
            key
            for key, entry in boundaries.items()
            if isinstance(entry, Mapping) and entry.get("state") == "failing"
        ),
        key=_failing_key,
    )
    narrowing = snapshot.narrowing if isinstance(snapshot.narrowing, Mapping) else {}
    for key in ("smallest_confirmed_failure", "current_failure"):
        value = narrowing.get(key)
        if not isinstance(value, str) or not value:
            continue
        resolved = _canonical_or_known(snapshot, inventory, value)
        if resolved is None:
            continue
        entry = _boundary_entry(boundaries, inventory, resolved)
        if isinstance(entry, Mapping):
            # A stale narrowing record must not resurrect a boundary whose
            # latest committed state is no longer failing.
            state = entry.get("state")
            if state not in (None, "failing"):
                continue
            return resolved
        return resolved
    for candidate in failing:
        resolved = _canonical_or_known(snapshot, inventory, candidate)
        if resolved is not None:
            return resolved
    return None


def ordered_step_ids(snapshot: AlignmentSnapshot) -> list[str]:
    """Return scenario step IDs in execution order, with a boundary fallback."""

    scenario = snapshot.scenario
    if isinstance(scenario, Mapping):
        path = scenario.get("path")
        if isinstance(path, (str, Path)) and str(path).strip():
            try:
                from inferref.alignment.hashing import tree_sha256
                from inferref.scenario.schema import load_scenario

                candidate = Path(path).expanduser().resolve()
                expected = scenario.get("tree_sha256")
                if expected and tree_sha256(candidate) != expected:
                    raise ValueError("scenario digest mismatch")
                loaded = load_scenario(candidate)
                return [step.id for step in loaded.steps]
            except Exception:
                pass
    from inferref.alignment.two_d import ordered_step_ids_from_boundaries

    return ordered_step_ids_from_boundaries(snapshot.boundaries or {})


def _resolve_inventory_scope(
    inventory: BoundaryInventory, scope: str
) -> Any:
    candidates: tuple[str, ...]
    if scope.startswith("operator:"):
        op_id = scope[len("operator:") :]
        candidates = (f"op:{op_id}", op_id)
    elif scope.startswith("op:"):
        candidates = (scope, scope[len("op:") :])
    elif scope.startswith("region:"):
        region_id = scope[len("region:") :]
        candidates = (f"region:{region_id}", region_id)
    else:
        candidates = (scope,)
    for candidate in candidates:
        boundary = inventory.resolve(candidate)
        if boundary is not None:
            return boundary
    return None


def _spatial_neighbors(
    inventory: BoundaryInventory, step_id: str, scope: str
) -> list[str]:
    from inferref.alignment.two_d import step_boundary_for_inventory

    boundary = _resolve_inventory_scope(inventory, scope)
    if boundary is None:
        return []
    neighbors: list[str] = []
    for parent_id in inventory.parent_ids(boundary.id):
        parent = inventory.resolve(parent_id)
        if parent is not None and parent.kind in {"region", "op"}:
            neighbors.append(step_boundary_for_inventory(step_id, parent))
    for child_id in inventory.child_ids(boundary.id):
        child = inventory.resolve(child_id)
        if child is not None and child.kind in {"region", "op"}:
            neighbors.append(step_boundary_for_inventory(step_id, child))
    return neighbors


def _temporal_neighbors(snapshot: AlignmentSnapshot, step_id: str) -> list[str]:
    steps = ordered_step_ids(snapshot)
    try:
        index = steps.index(step_id)
    except ValueError:
        return []
    neighbors: list[str] = []
    if index > 0:
        neighbors.append(f"step:{steps[index - 1]}")
    if index + 1 < len(steps):
        neighbors.append(f"step:{steps[index + 1]}")
    return neighbors


def _neighbor_boundaries(
    snapshot: AlignmentSnapshot,
    inventory: BoundaryInventory,
    failing_boundary: str,
) -> list[str]:
    if failing_boundary.startswith("step:"):
        raw = failing_boundary[len("step:") :]
        step_id, separator, scope = raw.partition("|")
        if separator and scope:
            scoped = _spatial_neighbors(inventory, step_id, scope)
            if scoped:
                return scoped
        return _temporal_neighbors(snapshot, step_id)
    boundary = inventory.resolve(failing_boundary)
    if boundary is None:
        return []
    neighbors = list(inventory.parent_ids(boundary.id))
    neighbors.extend(inventory.child_ids(boundary.id))
    return neighbors


def select_verify_boundaries(
    snapshot: AlignmentSnapshot,
    inventory: BoundaryInventory,
    failing_boundary: str,
    *,
    include_neighbors: bool = True,
) -> list[str]:
    """Return the failing boundary first followed by deduplicated neighbors."""

    selected = [failing_boundary]
    if not include_neighbors:
        return selected
    for neighbor in _neighbor_boundaries(snapshot, inventory, failing_boundary):
        if neighbor and neighbor != failing_boundary and neighbor not in selected:
            selected.append(neighbor)
    return selected


def evidence_order(events: Sequence[Any]) -> dict[str, int]:
    """Map evidence IDs to the sequence number of the event that committed them."""

    order: dict[str, int] = {}
    for event in events or ():
        seq = getattr(event, "seq", None)
        if not isinstance(seq, int) and isinstance(event, Mapping):
            seq = event.get("seq")
        if not isinstance(seq, int):
            continue
        evidence_ids = getattr(event, "evidence_ids", None)
        if evidence_ids is None and isinstance(event, Mapping):
            evidence_ids = event.get("evidence_ids", ())
        for evidence_id in evidence_ids or ():
            if isinstance(evidence_id, str) and seq > order.get(evidence_id, 0):
                order[evidence_id] = seq
    return order


def latest_evidence_for_boundary(
    evidence_values: Sequence[Evidence],
    order: Mapping[str, int],
    inventory: BoundaryInventory,
    boundary_id: str,
    *,
    results: Sequence[str] | None = None,
) -> Evidence | None:
    """Return the newest numerical evidence for one boundary."""

    target = inventory.resolve_id(boundary_id)
    candidates: list[Evidence] = []
    for evidence in evidence_values:
        if evidence.type != "numerical_comparison":
            continue
        subject = (
            evidence.subject.get("boundary")
            if isinstance(evidence.subject, Mapping)
            else None
        )
        if not isinstance(subject, str):
            continue
        if inventory.resolve_id(subject) != target:
            continue
        if results is not None and evidence.result not in results:
            continue
        candidates.append(evidence)
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda item: (order.get(item.id, 0), item.created_at, item.id),
    )


def previous_status(
    snapshot: AlignmentSnapshot,
    inventory: BoundaryInventory,
    evidence_values: Sequence[Evidence],
    order: Mapping[str, int],
    boundary_id: str,
) -> str | None:
    """Return the status of one boundary before verify_patch runs it."""

    evidence = latest_evidence_for_boundary(
        evidence_values, order, inventory, boundary_id
    )
    if evidence is not None:
        return evidence.result
    entry = _boundary_entry(snapshot.boundaries or {}, inventory, boundary_id)
    if isinstance(entry, Mapping):
        state = entry.get("state")
        if isinstance(state, str):
            return _STATE_TO_STATUS.get(state)
    return None


def _load_run_record(
    store_root: str | Path, evidence: Evidence
) -> Mapping[str, Any] | None:
    provenance = evidence.provenance if isinstance(evidence.provenance, Mapping) else {}
    run_record = provenance.get("run_record")
    if not isinstance(run_record, Mapping):
        return None
    relative = run_record.get("path")
    if not isinstance(relative, str) or not relative:
        return None
    try:
        payload = json.loads(
            (Path(store_root) / relative).read_text(encoding="utf-8")
        )
    except (OSError, ValueError, TypeError):
        return None
    return payload if isinstance(payload, Mapping) else None


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _integer(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _index_value(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return tuple(value)
    return value


def failure_details(
    store_root: str | Path, evidence: Evidence | None
) -> dict[str, Any]:
    """Extract max_abs_error and first-failure location from evidence/run record."""

    details = empty_failure_details()
    if evidence is None:
        return details
    observations = (
        evidence.observations if isinstance(evidence.observations, Mapping) else {}
    )
    first_failure = observations.get("first_failure")
    if isinstance(first_failure, Mapping):
        output = first_failure.get("output")
        if isinstance(output, str):
            details["output"] = output
        index = _integer(first_failure.get("index"))
        if index is not None:
            details["index"] = index
        error = _number(first_failure.get("max_abs_error"))
        if error is not None:
            details["max_abs_error"] = error

    record = _load_run_record(store_root, evidence)
    report = record.get("comparison") if isinstance(record, Mapping) else None
    if not isinstance(report, Mapping):
        return details

    report_first = report.get("first_failure")
    if isinstance(report_first, Mapping):
        metrics = (
            report_first.get("metrics")
            if isinstance(report_first.get("metrics"), Mapping)
            else report_first
        )
        if details["output"] is None:
            name = report_first.get("name") or report_first.get("output")
            if isinstance(name, str):
                details["output"] = name
        if details["max_abs_error"] is None:
            details["max_abs_error"] = _number(
                metrics.get("max_abs_error")
                if isinstance(metrics, Mapping)
                else None
            )
        if details["index"] is None and isinstance(metrics, Mapping):
            direct_index = _integer(metrics.get("index"))
            if direct_index is not None:
                details["index"] = direct_index
            else:
                mismatch = metrics.get("first_mismatch")
                if isinstance(mismatch, Mapping):
                    raw_index = mismatch.get("index")
                    if isinstance(raw_index, list):
                        details["index"] = _index_value(raw_index)
        for key in ("value_id", "producer_op_id", "execution_index"):
            value = _integer(report_first.get(key))
            if value is not None:
                details[key] = value

    if details["max_abs_error"] is None:
        comparisons = report.get("comparisons")
        if isinstance(comparisons, Sequence):
            errors: list[float] = []
            for comparison in comparisons:
                if not isinstance(comparison, Mapping):
                    continue
                metrics = comparison.get("metrics")
                if not isinstance(metrics, Mapping):
                    continue
                error = _number(metrics.get("max_abs_error"))
                if error is not None:
                    errors.append(error)
            if errors:
                details["max_abs_error"] = max(errors)
    return details


def _failure_location_changed(
    before: Mapping[str, Any], after: Mapping[str, Any]
) -> bool:
    for key in _FAILURE_LOCATION_KEYS:
        old = before.get(key)
        new = after.get(key)
        if old is None or new is None:
            continue
        if _index_value(old) != _index_value(new):
            return True
    return False


def first_failure_moved(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    *,
    current_status: str,
    neighbor_results: Sequence[Mapping[str, Any]],
) -> bool:
    """Return whether the divergence moved after the patch."""

    if current_status in ("fail", "error"):
        return _failure_location_changed(before, after)
    if current_status == "pass":
        return any(
            item.get("status") in ("fail", "error") for item in neighbor_results
        )
    return False


__all__ = [
    "empty_failure_details",
    "evidence_order",
    "failure_details",
    "first_failure_moved",
    "latest_evidence_for_boundary",
    "ordered_step_ids",
    "previous_status",
    "resolve_active_failing_boundary",
    "select_verify_boundaries",
]
