"""Two-dimensional (Step x Layer) alignment helpers for session v0.2.

The helpers in this module are deliberately independent from the store and
planner loops: temporal midpoint search, spatial prefix narrowing, carried
state hashing, and minimal testcase materialization can each be unit-tested on
small synthetic fixtures without starting an engine.
"""

from __future__ import annotations

import json
import re
import shutil
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from inferref.alignment.boundaries import (
    Boundary,
    BoundaryInventory,
    inventory_boundaries,
)
from inferref.alignment.hashing import (
    HashingError,
    canonical_json_sha256,
    sha256_file,
    tree_sha256,
)
from inferref.alignment.narrowing import binary_search_probe, serial_chain_children
from inferref.ir.graph import Graph
from inferref.scenario.schema import Scenario, load_scenario, split_reference
from inferref.tensor import codec
from inferref.testcase.validate import TestcaseValidationError, require_valid_testcase

_SLUG_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")


# -- boundary IDs ---------------------------------------------------------


def step_boundary_id(step_id: str) -> str:
    """Return the temporal boundary ID for one scenario step."""

    return f"step:{step_id}"


def step_region_boundary_id(step_id: str, region_id: object) -> str:
    """Return the spatial boundary ID for a stored trace region at one step."""

    return f"step:{step_id}|region:{region_id}"


def step_operator_boundary_id(step_id: str, op_id: object) -> str:
    """Return the spatial boundary ID for a leaf operator at one step."""

    return f"step:{step_id}|operator:{op_id}"


def _slug(value: object) -> str:
    text = _SLUG_UNSAFE.sub("-", str(value)).strip("-")
    if text in {"", ".", ".."}:
        return "value"
    return text


def _region_scope(boundary: Boundary) -> str:
    metadata = boundary.metadata or {}
    raw = metadata.get("region_id")
    if raw is not None:
        return str(raw)
    if boundary.id.startswith("region:"):
        return boundary.id[len("region:") :]
    return boundary.id


def _operator_scope(boundary: Boundary) -> str:
    metadata = boundary.metadata or {}
    raw = metadata.get("operator_id")
    if raw is not None:
        return str(raw)
    if boundary.id.startswith("op:"):
        return boundary.id[len("op:") :]
    return boundary.id


def step_boundary_for_inventory(step_id: str, boundary: Boundary) -> str:
    """Return the step-scoped boundary ID for an inventory boundary."""

    if boundary.kind == "region":
        return step_region_boundary_id(step_id, _region_scope(boundary))
    if boundary.kind == "op":
        return step_operator_boundary_id(step_id, _operator_scope(boundary))
    return step_region_boundary_id(step_id, boundary.id)


def _inventory_id_from_scope(
    inventory: BoundaryInventory, scope: str
) -> str | None:
    """Resolve a ``region:<id>`` / ``operator:<id>`` scope to an inventory ID."""

    candidates: tuple[str, ...]
    if scope.startswith("operator:"):
        op_id = scope[len("operator:") :]
        candidates = (f"op:{op_id}", op_id)
    elif scope.startswith("op:"):
        candidates = (scope, scope[len("op:") :])
    elif scope.startswith("region:"):
        region_id = scope[len("region:") :]
        candidates = (f"region:{region_id}", region_id)
    elif scope.startswith("module:"):
        candidates = (scope,)
    else:
        candidates = (scope,)
    for candidate in candidates:
        resolved = inventory.resolve(candidate)
        if resolved is not None:
            return resolved.id
    return None


def _isolated_region_identity(
    inventory: BoundaryInventory, canonical_id: str
) -> tuple[str, str]:
    """Return ``(isolated_region, step_scoped_boundary)`` for a canonical ID."""

    boundary = inventory.resolve(canonical_id)
    if boundary is None:
        return canonical_id, canonical_id
    if boundary.kind == "region":
        raw = _region_scope(boundary)
        return f"region:{raw}", f"region:{raw}"
    if boundary.kind == "op":
        raw = _operator_scope(boundary)
        return f"operator:{raw}", f"operator:{raw}"
    return boundary.id, boundary.id


# -- state hashing --------------------------------------------------------


def _hash_path(path: str | Path) -> dict[str, Any]:
    candidate = Path(path)
    if candidate.is_dir():
        try:
            return {"kind": "tree", "sha256": tree_sha256(candidate)}
        except HashingError as exc:
            return {"kind": "tree", "error": str(exc)}
    if candidate.is_file():
        try:
            return {"kind": "file", "sha256": sha256_file(candidate)}
        except HashingError as exc:
            return {"kind": "file", "error": str(exc)}
    return {"kind": "missing"}


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return _hash_path(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def state_sha256(
    inputs: str | Path | Mapping[str, Any] | Sequence[Any] | None = None,
    state_files: Mapping[str, str | Path] | None = None,
) -> str:
    """Hash step testcase inputs plus carried state files deterministically.

    ``inputs`` may be a testcase/inputs directory (hashed with ``tree_sha256``)
    or a JSON-like mapping.  ``state_files`` maps state-slot names to files (or
    directories).  Missing files are represented by a stable marker so a
    changed presence/absence still changes the digest.
    """

    if inputs is None:
        input_record: Any = None
    elif isinstance(inputs, (str, Path)):
        input_record = _hash_path(inputs)
    elif isinstance(inputs, Mapping):
        input_record = {
            str(key): _jsonable(inputs[key]) for key in sorted(inputs, key=str)
        }
    elif isinstance(inputs, Sequence) and not isinstance(inputs, (bytes, bytearray)):
        input_record = [_jsonable(item) for item in inputs]
    else:
        input_record = _jsonable(inputs)

    state_record: dict[str, Any] = {}
    for name in sorted(state_files or {}, key=str):
        value = (state_files or {})[name]
        if isinstance(value, (str, Path)):
            state_record[str(name)] = _hash_path(value)
        else:
            state_record[str(name)] = _jsonable(value)
    return canonical_json_sha256({"inputs": input_record, "state": state_record})


def step_evidence_stale(
    boundary_entry: Mapping[str, Any] | Any,
    current_state_sha256: str,
) -> bool:
    """Return True when a recorded step state digest no longer matches."""

    if isinstance(boundary_entry, Mapping):
        recorded = boundary_entry.get("state_sha256")
    else:
        recorded = getattr(boundary_entry, "state_sha256", None)
    return isinstance(recorded, str) and recorded != current_state_sha256


# -- temporal midpoint search --------------------------------------------


@dataclass(frozen=True)
class TemporalProbe:
    """Result of the deterministic temporal midpoint search."""

    next_probe: str | None
    isolated_step: str | None
    low: int
    high: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "next_probe": self.next_probe,
            "isolated_step": self.isolated_step,
            "low": self.low,
            "high": self.high,
        }


def _normalize_step_ids(
    step_ids: Sequence[str],
    values: Sequence[str] | Mapping[str, Any],
    *,
    wanted_state: str | None = None,
) -> list[int]:
    positions = {step_id: index for index, step_id in enumerate(step_ids)}
    if isinstance(values, Mapping):
        candidates = [
            key
            for key, state in values.items()
            if wanted_state is None or state == wanted_state
        ]
    else:
        candidates = list(values)
    result: list[int] = []
    for value in candidates:
        text = str(value)
        if text.startswith("step:") and "|" not in text:
            text = text[len("step:") :]
        if text in positions:
            result.append(positions[text])
    return result


def temporal_midpoint_search(
    step_ids: Sequence[str],
    *,
    verified: Sequence[str] | Mapping[str, Any] = (),
    failing: Sequence[str] | Mapping[str, Any] = (),
) -> TemporalProbe:
    """Probe the midpoint of the still-unbounded step interval.

    ``step_ids`` is the ordered scenario step list.  ``verified`` and
    ``failing`` may contain raw step IDs or ``step:<id>`` boundary IDs, or a
    mapping of boundary ID to boundary state.  The midpoint is
    ``(low + high + 1) // 2``; when ``high == low + 1`` the failing step at
    ``high`` is isolated and no probe is returned.
    """

    ids = list(step_ids)
    if not ids:
        return TemporalProbe(None, None, -1, -1)
    verified_positions = _normalize_step_ids(ids, verified, wanted_state="verified")
    failing_positions = _normalize_step_ids(ids, failing, wanted_state="failing")
    low = max(verified_positions, default=-1)
    high = min(failing_positions, default=len(ids))
    if high <= low:
        return TemporalProbe(None, None, low, high)
    if high == low + 1:
        isolated = ids[high] if high < len(ids) else None
        return TemporalProbe(None, isolated, low, high)
    midpoint = (low + high + 1) // 2
    if midpoint >= len(ids):
        return TemporalProbe(None, None, low, high)
    return TemporalProbe(step_boundary_id(ids[midpoint]), None, low, high)


# -- spatial search -------------------------------------------------------


@dataclass(frozen=True)
class SpatialProbe:
    """Result of spatial serial-prefix narrowing at an isolated step."""

    next_probe: str | None
    isolated_region: str | None
    isolated_boundary: str | None = None
    root_boundary: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "next_probe": self.next_probe,
            "isolated_region": self.isolated_region,
            "isolated_boundary": self.isolated_boundary,
            "root_boundary": self.root_boundary,
        }


def _entry_state(entry: Any) -> str | None:
    if isinstance(entry, str):
        return entry
    if isinstance(entry, Mapping):
        for key in ("state", "status", "aggregate_state"):
            value = entry.get(key)
            if isinstance(value, str):
                return value
    return None


def _select_root_boundary(
    inventory: BoundaryInventory, root_boundary_id: str | None
) -> Boundary | None:
    if root_boundary_id is not None:
        return inventory.resolve(root_boundary_id)
    roots = [
        boundary
        for boundary in inventory.canonical_boundaries
        if inventory.parents.get(boundary.id) is None
    ]
    if len(roots) != 1:
        return None
    return roots[0]


def spatial_search_at_step(
    inventory: BoundaryInventory,
    step_id: str,
    boundaries: Mapping[str, Any] | None = None,
    *,
    graph: Graph | None = None,
    root_boundary_id: str | None = None,
) -> SpatialProbe:
    """Run the existing serial-prefix midpoint search at one isolated step."""

    boundaries = boundaries or {}
    root = _select_root_boundary(inventory, root_boundary_id)
    if root is None:
        return SpatialProbe(None, None, None, None)

    prefix = f"step:{step_id}|"
    verified: set[str] = set()
    failing: set[str] = set()
    state_by_canonical: dict[str, str] = {}
    for key, entry in boundaries.items():
        if not isinstance(key, str) or not key.startswith(prefix):
            continue
        canonical = _inventory_id_from_scope(inventory, key[len(prefix) :])
        if canonical is None:
            continue
        state = _entry_state(entry)
        if state is None:
            continue
        state_by_canonical[canonical] = state
        if state == "verified":
            verified.add(canonical)
        elif state == "failing":
            failing.add(canonical)

    step_state = _entry_state(boundaries.get(step_boundary_id(step_id)))
    # A failing step means the whole-model region at that step is failing
    # unless explicit spatial evidence says otherwise.
    if root.id not in verified and step_state in {"failing", None}:
        failing.add(root.id)

    current_parent = root.id
    for _ in range(len(inventory.canonical_boundaries) + 1):
        probe = binary_search_probe(
            inventory,
            current_parent,
            verified=tuple(verified),
            failing=tuple(failing),
            graph=graph,
        )
        if probe is None:
            if serial_chain_children(inventory, current_parent, graph=graph):
                # Children exist but no probe remains: all children verified
                # (interaction gap) or the chain is not serial. Do not claim
                # a false region isolation.
                return SpatialProbe(None, None, None, root.id)
            isolated_region, scope = _isolated_region_identity(inventory, current_parent)
            if scope.startswith("region:"):
                isolated_boundary = step_region_boundary_id(
                    step_id, scope[len("region:") :]
                )
            elif scope.startswith("operator:"):
                isolated_boundary = step_operator_boundary_id(
                    step_id, scope[len("operator:") :]
                )
            else:
                isolated_boundary = step_region_boundary_id(step_id, scope)
            return SpatialProbe(None, isolated_region, isolated_boundary, root.id)
        probe_canonical = inventory.resolve_id(probe)
        probe_state = state_by_canonical.get(probe_canonical)
        if probe_state == "failing":
            if serial_chain_children(inventory, probe_canonical, graph=graph):
                current_parent = probe_canonical
                continue
            isolated_region, scope = _isolated_region_identity(
                inventory, probe_canonical
            )
            if scope.startswith("region:"):
                isolated_boundary = step_region_boundary_id(
                    step_id, scope[len("region:") :]
                )
            elif scope.startswith("operator:"):
                isolated_boundary = step_operator_boundary_id(
                    step_id, scope[len("operator:") :]
                )
            else:
                isolated_boundary = step_region_boundary_id(step_id, scope)
            return SpatialProbe(None, isolated_region, isolated_boundary, root.id)
        if probe_state == "verified":
            # Defensive: a verified child should not be returned as a probe.
            return SpatialProbe(None, None, None, root.id)
        if probe_state in {"blocked", "unsupported", "stale"}:
            return SpatialProbe(None, None, None, root.id)
        probe_boundary = inventory.resolve(probe_canonical)
        if probe_boundary is None:
            return SpatialProbe(None, None, None, root.id)
        return SpatialProbe(
            step_boundary_for_inventory(step_id, probe_boundary),
            None,
            None,
            root.id,
        )
    return SpatialProbe(None, None, None, root.id)


# -- minimal testcase materialization ------------------------------------


@dataclass(frozen=True)
class MinimalTestcasePlan:
    """Structured plan for the minimal testcase at ``(step, region)``."""

    step: str
    region: str
    boundary: str | None
    testcase_path: str | None
    state_inputs: dict[str, Any] = field(default_factory=dict)
    materialized: bool = False
    state_sha256: str | None = None
    diagnostic: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "step": self.step,
            "region": self.region,
            "testcase_path": self.testcase_path,
            "state_inputs": self.state_inputs,
            "materialized": self.materialized,
        }
        if self.boundary is not None:
            result["boundary"] = self.boundary
        if self.state_sha256 is not None:
            result["state_sha256"] = self.state_sha256
        if self.diagnostic is not None:
            result["diagnostic"] = self.diagnostic
        return result


def _scenario_relative(scenario: Scenario, path: Path) -> str:
    try:
        return path.resolve().relative_to(scenario.root).as_posix()
    except ValueError:
        return str(path)


def _state_init_path(scenario: Scenario, state_name: str) -> Path | None:
    for slot in scenario.state:
        if slot.name != state_name or slot.init is None:
            continue
        parsed = split_reference(slot.init)
        if parsed is None or parsed[0] != "scenario.inputs":
            return None
        return scenario.root / "inputs" / f"{parsed[1]}.irtensor"
    return None


def _carried_state_source(
    scenario: Scenario, step_index: int, state_name: str
) -> tuple[str | None, str | None, Path] | None:
    for index in range(step_index - 1, -1, -1):
        previous = scenario.steps[index]
        for role, reference in previous.output_bindings.items():
            if split_reference(reference) == ("state", state_name):
                return (
                    previous.id,
                    role,
                    previous.testcase / "reference" / f"{role}.irtensor",
                )
    init_path = _state_init_path(scenario, state_name)
    if init_path is not None:
        return (None, None, init_path)
    return None


def _resolve_step_inputs(
    scenario: Scenario, step_index: int
) -> tuple[dict[str, Path], dict[str, Any], list[dict[str, Any]]]:
    step = scenario.steps[step_index]
    sources: dict[str, Path] = {}
    state_inputs: dict[str, Any] = {}
    diagnostics: list[dict[str, Any]] = []
    for role, reference in step.input_bindings.items():
        parsed = split_reference(reference)
        if parsed is None:
            diagnostics.append(
                {
                    "code": "alignment_binding_invalid",
                    "message": f"input binding {role!r} has invalid reference {reference!r}",
                    "step": step.id,
                    "role": role,
                }
            )
            continue
        prefix, name = parsed
        if prefix == "state":
            carried = _carried_state_source(scenario, step_index, name)
            if carried is None:
                diagnostics.append(
                    {
                        "code": "alignment_state_missing",
                        "message": (
                            f"required carried state {name!r} for step {step.id!r} "
                            "has no producer or initialization"
                        ),
                        "step": step.id,
                        "state": name,
                        "role": role,
                    }
                )
                continue
            from_step, from_role, source = carried
            if not source.is_file():
                diagnostics.append(
                    {
                        "code": "alignment_state_missing",
                        "message": (
                            f"required carried state {name!r} for step {step.id!r} "
                            f"is missing: {_scenario_relative(scenario, source)}"
                        ),
                        "step": step.id,
                        "state": name,
                        "role": role,
                        "from_step": from_step,
                        "from_role": from_role,
                        "source": _scenario_relative(scenario, source),
                    }
                )
                continue
            sources[role] = source
            state_inputs[role] = {
                "state": name,
                "role": role,
                "from_step": from_step,
                "from_role": from_role,
                "source": _scenario_relative(scenario, source),
                "sha256": sha256_file(source),
            }
        elif prefix == "scenario.inputs":
            source = scenario.root / "inputs" / f"{name}.irtensor"
            if not source.is_file():
                diagnostics.append(
                    {
                        "code": "alignment_input_missing",
                        "message": (
                            f"scenario input {name!r} for step {step.id!r} is missing"
                        ),
                        "step": step.id,
                        "role": role,
                        "input": name,
                    }
                )
                continue
            sources[role] = source
        else:
            diagnostics.append(
                {
                    "code": "alignment_binding_unsupported",
                    "message": (
                        f"input binding {role!r} uses unsupported reference {reference!r}"
                    ),
                    "step": step.id,
                    "role": role,
                }
            )
    return sources, state_inputs, diagnostics


def _patch_materialized_manifest(
    staging: Path,
    sources: Mapping[str, Path],
) -> dict[str, Any] | None:
    manifest_path = staging / "testcase.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {
            "code": "alignment_testcase_invalid",
            "message": f"cannot read materialized testcase manifest: {exc}",
        }
    if not isinstance(manifest, dict):
        return {
            "code": "alignment_testcase_invalid",
            "message": "materialized testcase manifest must be a JSON object",
        }
    inputs = manifest.get("inputs", [])
    if not isinstance(inputs, list):
        return {
            "code": "alignment_testcase_invalid",
            "message": "materialized testcase inputs must be an array",
        }
    by_name = {
        item["name"]: item
        for item in inputs
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    }
    values = manifest.get("values", [])
    values_by_id = {
        item["id"]: item
        for item in values
        if isinstance(item, dict) and isinstance(item.get("id"), int)
    }
    inputs_dir = staging / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    for role, source in sources.items():
        record = by_name.get(role)
        if record is None:
            return {
                "code": "alignment_role_unknown",
                "message": f"input role {role!r} is not present in step testcase",
                "role": role,
            }
        destination = inputs_dir / f"{role}.irtensor"
        shutil.copyfile(source, destination)
        header = codec.read_header(destination).to_metadata()
        for field_name in ("dtype", "shape", "stride", "storage_offset", "numel", "nbytes"):
            if field_name in record and field_name in header and record[field_name] != header[field_name]:
                return {
                    "code": "alignment_state_invalid",
                    "message": (
                        f"carried input {role!r} {field_name} {header[field_name]!r} "
                        f"does not match the step testcase expectation {record[field_name]!r}"
                    ),
                    "role": role,
                    "field": field_name,
                }
        record.update({"payload": f"inputs/{role}.irtensor", **header})
        value_id = record.get("value_id")
        if value_id in values_by_id:
            values_by_id[value_id].update(header)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return None


def build_minimal_testcase_plan(
    scenario: Scenario | str | Path,
    step_id: str,
    region: str,
    *,
    session_root: str | Path | None = None,
    boundary: str | None = None,
    materialize: bool = True,
) -> MinimalTestcasePlan:
    """Plan and optionally materialize the minimal testcase for one step/region.

    Carried state inputs are resolved from the most recent previous step that
    writes the required state slot, or from the scenario's declared state
    initialization when no previous step writes it.  Missing state fails closed
    with a structured diagnostic and no partially materialized testcase.
    """

    if not isinstance(scenario, Scenario):
        try:
            scenario = load_scenario(scenario)
        except Exception as exc:
            return MinimalTestcasePlan(
                step=step_id,
                region=region,
                boundary=boundary,
                testcase_path=None,
                state_inputs={},
                materialized=False,
                diagnostic={
                    "code": "alignment_scenario_unavailable",
                    "message": str(exc),
                    "step": step_id,
                },
            )
    step_index = next(
        (index for index, step in enumerate(scenario.steps) if step.id == step_id),
        None,
    )
    if step_index is None:
        return MinimalTestcasePlan(
            step=step_id,
            region=region,
            boundary=boundary,
            testcase_path=None,
            state_inputs={},
            materialized=False,
            diagnostic={
                "code": "alignment_step_missing",
                "message": f"scenario has no step {step_id!r}",
                "step": step_id,
            },
        )
    try:
        sources, state_inputs, diagnostics = _resolve_step_inputs(scenario, step_index)
    except (HashingError, OSError, ValueError) as exc:
        return MinimalTestcasePlan(
            step=step_id,
            region=region,
            boundary=boundary,
            testcase_path=None,
            state_inputs={},
            materialized=False,
            diagnostic={
                "code": "alignment_state_invalid",
                "message": str(exc),
                "step": step_id,
                "region": region,
            },
        )
    if diagnostics:
        return MinimalTestcasePlan(
            step=step_id,
            region=region,
            boundary=boundary,
            testcase_path=None,
            state_inputs=state_inputs,
            materialized=False,
            diagnostic=diagnostics[0],
        )
    if not materialize or session_root is None:
        return MinimalTestcasePlan(
            step=step_id,
            region=region,
            boundary=boundary,
            testcase_path=None,
            state_inputs=state_inputs,
            materialized=False,
        )

    root = Path(session_root).resolve()
    step_slug = _slug(step_id)
    region_slug = _slug(region)
    parent = root / "testcases" / "two_d" / step_slug
    staging = parent / f".tmp-{region_slug}-{uuid.uuid4().hex}"
    try:
        parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(scenario.steps[step_index].testcase, staging)
        patch_error = _patch_materialized_manifest(staging, sources)
        if patch_error is not None:
            return MinimalTestcasePlan(
                step=step_id,
                region=region,
                boundary=boundary,
                testcase_path=None,
                state_inputs=state_inputs,
                materialized=False,
                diagnostic={**patch_error, "step": step_id, "region": region},
            )
        try:
            require_valid_testcase(staging)
        except (TestcaseValidationError, OSError, ValueError) as exc:
            return MinimalTestcasePlan(
                step=step_id,
                region=region,
                boundary=boundary,
                testcase_path=None,
                state_inputs=state_inputs,
                materialized=False,
                diagnostic={
                    "code": "alignment_testcase_invalid",
                    "message": str(exc),
                    "step": step_id,
                    "region": region,
                },
            )
        state_files = {
            info["state"]: sources[role]
            for role, info in state_inputs.items()
            if role in sources
        }
        digest = state_sha256(
            inputs=staging / "inputs", state_files=state_files
        )
        content_digest = tree_sha256(staging)[:16]
        rel_posix = f"testcases/two_d/{step_slug}/{region_slug}-{content_digest}"
        destination = root / rel_posix
        destination.resolve().relative_to(root)
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            staging.rename(destination)
        return MinimalTestcasePlan(
            step=step_id,
            region=region,
            boundary=boundary,
            testcase_path=rel_posix,
            state_inputs=state_inputs,
            materialized=True,
            state_sha256=digest,
        )
    except (OSError, ValueError, HashingError) as exc:
        return MinimalTestcasePlan(
            step=step_id,
            region=region,
            boundary=boundary,
            testcase_path=None,
            state_inputs=state_inputs,
            materialized=False,
            diagnostic={
                "code": "alignment_materialization_failed",
                "message": str(exc),
                "step": step_id,
                "region": region,
            },
        )
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


# -- two-dimensional plan projection -------------------------------------


@dataclass(frozen=True)
class TwoDPlan:
    """The ``two_d`` response object added to v0.2 plan/narrow responses."""

    phase: str
    next_probe: str | None
    isolated_step: str | None
    isolated_region: str | None
    boundary_evaluations: int
    minimal_testcase: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "next_probe": self.next_probe,
            "isolated_step": self.isolated_step,
            "isolated_region": self.isolated_region,
            "boundary_evaluations": self.boundary_evaluations,
            "minimal_testcase": self.minimal_testcase,
        }


def _session_value(session: Any, key: str, default: Any = None) -> Any:
    if session is None:
        return default
    if isinstance(session, Mapping):
        return session.get(key, default)
    return getattr(session, key, default)


def session_is_v0_2(session: Any) -> bool:
    """Return True when a session snapshot declares the v0.2 session version."""

    if session is None:
        return False
    return (
        _session_value(session, "session_version") == "0.2"
        or _session_value(session, "format_version") == "0.2"
    )


def _session_boundaries(session: Any) -> Mapping[str, Any]:
    value = _session_value(session, "boundaries", {})
    return value if isinstance(value, Mapping) else {}


def _step_state_map(boundaries: Mapping[str, Any]) -> dict[str, str]:
    result: dict[str, str] = {}
    for key, entry in boundaries.items():
        if not isinstance(key, str) or not key.startswith("step:") or "|" in key:
            continue
        state = _entry_state(entry)
        if state is not None:
            result[key[len("step:") :]] = state
    return result


def _natural_key(value: str) -> tuple[Any, ...]:
    parts = re.split(r"(\d+)", value)
    return tuple((0, int(part)) if part.isdigit() else (1, part) for part in parts)


def ordered_step_ids_from_boundaries(boundaries: Mapping[str, Any]) -> list[str]:
    """Fallback ordering when the scenario manifest is unavailable."""

    ids = [
        key[len("step:") :]
        for key in boundaries
        if isinstance(key, str) and key.startswith("step:") and "|" not in key
    ]
    return sorted(ids, key=_natural_key)


def count_boundary_evaluations(boundaries: Mapping[str, Any]) -> int:
    """Count evaluated 2D boundaries (verified/failing) recorded in the session."""

    count = 0
    for key, entry in boundaries.items():
        if not isinstance(key, str) or not key.startswith("step:"):
            continue
        state = _entry_state(entry)
        if state in {"verified", "failing"}:
            count += 1
    return count


def _resolve_scenario(
    session: Any, scenario: Any
) -> tuple[Scenario | None, str | None]:
    candidate = scenario
    expected_digest: str | None = None
    session_scenario = _session_value(session, "scenario")
    if isinstance(session_scenario, Mapping):
        expected_digest = session_scenario.get("tree_sha256")
    if candidate is None:
        if isinstance(session_scenario, Mapping):
            candidate = session_scenario.get("path")
        elif isinstance(session_scenario, str):
            candidate = session_scenario
    if candidate is None:
        return None, "session does not carry a scenario reference"
    if isinstance(candidate, Scenario):
        return candidate, None
    if isinstance(candidate, Mapping):
        expected_digest = candidate.get("tree_sha256", expected_digest)
        candidate = candidate.get("path")
    if not isinstance(candidate, (str, Path)) or not str(candidate).strip():
        return None, "scenario reference has no usable path"
    path = Path(candidate).expanduser().resolve()
    if not path.is_dir():
        return None, f"scenario path is not a directory: {path}"
    if expected_digest:
        try:
            actual_digest = tree_sha256(path)
        except HashingError as exc:
            return None, str(exc)
        if actual_digest != expected_digest:
            return None, (
                f"scenario digest mismatch: session expects {expected_digest}, "
                f"actual {actual_digest}"
            )
    try:
        return load_scenario(path), None
    except Exception as exc:
        return None, str(exc)


def compute_two_d_plan(
    package_or_graph: Any,
    session: Any,
    *,
    scenario: Any = None,
    session_root: str | Path | None = None,
    inventory: BoundaryInventory | None = None,
    materialize: bool = False,
) -> TwoDPlan:
    """Compute the deterministic 2D narrowing projection for a v0.2 session."""

    boundaries = _session_boundaries(session)
    scenario_obj, scenario_error = _resolve_scenario(session, scenario)
    if scenario_obj is not None:
        step_ids = [step.id for step in scenario_obj.steps]
    else:
        step_ids = ordered_step_ids_from_boundaries(boundaries)
    step_states = _step_state_map(boundaries)
    temporal = temporal_midpoint_search(
        step_ids,
        verified=[
            step_id
            for step_id, state in step_states.items()
            if state == "verified"
        ],
        failing=[
            step_id
            for step_id, state in step_states.items()
            if state == "failing"
        ],
    )
    evaluations = count_boundary_evaluations(boundaries)
    if temporal.isolated_step is None:
        return TwoDPlan(
            phase="temporal",
            next_probe=temporal.next_probe,
            isolated_step=None,
            isolated_region=None,
            boundary_evaluations=evaluations,
            minimal_testcase=None,
        )

    if inventory is None:
        if not hasattr(package_or_graph, "graph"):
            raise TypeError(
                "compute_two_d_plan requires a TracePackage or an explicit boundary inventory"
            )
        inventory = inventory_boundaries(package_or_graph)
    graph = getattr(
        package_or_graph,
        "graph",
        package_or_graph if isinstance(package_or_graph, Graph) else None,
    )
    isolated_step = temporal.isolated_step
    spatial = spatial_search_at_step(
        inventory,
        isolated_step,
        boundaries,
        graph=graph,
    )
    if spatial.isolated_region is None:
        return TwoDPlan(
            phase="spatial",
            next_probe=spatial.next_probe,
            isolated_step=isolated_step,
            isolated_region=None,
            boundary_evaluations=evaluations,
            minimal_testcase=None,
        )

    if scenario_obj is None:
        minimal = MinimalTestcasePlan(
            step=isolated_step,
            region=spatial.isolated_region,
            boundary=spatial.isolated_boundary,
            testcase_path=None,
            state_inputs={},
            materialized=False,
            diagnostic={
                "code": "alignment_scenario_unavailable",
                "message": scenario_error or "scenario is unavailable",
                "step": isolated_step,
                "region": spatial.isolated_region,
            },
        ).to_dict()
    else:
        minimal = build_minimal_testcase_plan(
            scenario_obj,
            isolated_step,
            spatial.isolated_region,
            session_root=session_root if materialize else None,
            boundary=spatial.isolated_boundary,
            materialize=materialize,
        ).to_dict()
    return TwoDPlan(
        phase="isolated",
        next_probe=None,
        isolated_step=isolated_step,
        isolated_region=spatial.isolated_region,
        boundary_evaluations=evaluations,
        minimal_testcase=minimal,
    )


__all__ = [
    "MinimalTestcasePlan",
    "SpatialProbe",
    "TemporalProbe",
    "TwoDPlan",
    "build_minimal_testcase_plan",
    "compute_two_d_plan",
    "count_boundary_evaluations",
    "ordered_step_ids_from_boundaries",
    "session_is_v0_2",
    "spatial_search_at_step",
    "state_sha256",
    "step_boundary_for_inventory",
    "step_boundary_id",
    "step_evidence_stale",
    "step_operator_boundary_id",
    "step_region_boundary_id",
    "temporal_midpoint_search",
]
