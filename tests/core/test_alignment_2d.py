"""Two-dimensional (Step x Layer) alignment session v0.2 coverage.

The fixture is a synthetic 16-step x 28-layer stateful chain built with numpy
only (no PyTorch).  Its fake evaluator passes steps 0..10 and fails from step
11; at the isolated failing step it passes layers 0..18 and fails from layer
19.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from inferref.agent.protocol import EngineAdapter
from inferref.agent.service import alignment_init, alignment_narrow, alignment_plan
from inferref.alignment import (
    AlignmentRunner,
    AlignmentStore,
    build_minimal_testcase_plan,
    compute_narrowing,
    inventory_boundaries,
    plan_alignment,
    session_is_v0_2,
    spatial_search_at_step,
    state_sha256,
    step_boundary_id,
    step_evidence_stale,
    step_operator_boundary_id,
    step_region_boundary_id,
    temporal_midpoint_search,
)
from inferref.cli.main import main
from inferref.ir.graph import Graph
from inferref.ir.manifest import Manifest
from inferref.ir.operator import OperatorRecord
from inferref.ir.package import TracePackage
from inferref.ir.region import RegionRecord
from inferref.ir.tensor_value import CaptureInfo, TensorValueRecord
from inferref.ir.values import TensorRef
from inferref.region.boundary import derive_boundary
from inferref.scenario.schema import load_scenario
from inferref.tensor import codec
from inferref.tensor.codec import write_array

NUM_STEPS = 16
NUM_LAYERS = 28
FAULT_STEP = 11
FAULT_LAYER = 19


def _build_layered_package(
    root: Path | None = None, num_layers: int = NUM_LAYERS
) -> TracePackage:
    graph = Graph()
    values: list[TensorValueRecord] = [
        TensorValueRecord(
            id=1,
            shape=(2,),
            stride=(1,),
            dtype="float32",
            capture=CaptureInfo(mode="full", payload="payloads/v1.irtensor"),
        )
    ]
    operators: list[OperatorRecord] = []
    layer_ops: list[list[int]] = []
    state = {"value": 2, "op": 1000, "execution": 0}

    def add_op(name: str, inputs: tuple[int, ...]) -> int:
        op_id = state["op"]
        value_id = state["value"]
        operators.append(
            OperatorRecord(
                id=op_id,
                execution_index=state["execution"],
                op=name,
                result=TensorRef(value_id),
                positional_args=tuple(TensorRef(value) for value in inputs),
            )
        )
        values.append(
            TensorValueRecord(
                id=value_id,
                shape=(2,),
                stride=(1,),
                dtype="float32",
                producer=op_id,
                capture=CaptureInfo(
                    mode="full", payload=f"payloads/v{value_id}.irtensor"
                ),
            )
        )
        state["op"] += 1
        state["value"] += 1
        state["execution"] += 1
        return op_id

    previous = 1
    for layer in range(num_layers):
        op_id = add_op(f"layer_{layer}", (previous,))
        layer_ops.append([op_id])
        previous = state["value"] - 1

    graph.values = values
    graph.operators = operators
    graph.reindex()

    regions: list[RegionRecord] = []

    def add_region(name: str, node_ids: list[int]) -> None:
        inputs, outputs = derive_boundary(graph, node_ids)
        regions.append(
            RegionRecord(
                id=len(regions),
                name=name,
                node_ids=tuple(node_ids),
                inputs=tuple(inputs),
                outputs=tuple(outputs),
            )
        )

    all_nodes = [op.id for op in graph.ops_in_execution_order()]
    add_region("WholeModel@prefill", all_nodes)
    for index, nodes in enumerate(layer_ops):
        add_region(f"TransformerBlock@layers.{index}", nodes)

    return TracePackage(manifest=Manifest(), graph=graph, regions=regions, root=root)


def _write_trace(root: Path, package: TracePackage) -> TracePackage:
    payloads = root / "payloads"
    payloads.mkdir(parents=True, exist_ok=True)
    for value in package.graph.values:
        payload = value.capture.payload if value.capture else None
        if payload:
            path = root / payload
            path.parent.mkdir(parents=True, exist_ok=True)
            write_array(
                path,
                np.arange(value.shape[0] if value.shape else 1, dtype=np.float32),
            )
    package.root = root
    package.save(root)
    return package


def _write_minimal_testcase(case_dir: Path, name: str) -> None:
    (case_dir / "inputs").mkdir(parents=True, exist_ok=True)
    (case_dir / "reference").mkdir(parents=True, exist_ok=True)
    cache_path = codec.write_array(
        case_dir / "inputs" / "cache.irtensor",
        np.array([0.0, 1.0], dtype=np.float32),
    )
    out_path = codec.write_array(
        case_dir / "reference" / "cache_out.irtensor",
        np.array([1.0, 2.0], dtype=np.float32),
    )
    metadata = lambda path: codec.read(path).to_metadata()
    manifest = {
        "format": "inferref-testcase",
        "format_version": "0.2",
        "name": name,
        "origin": {"generator": "tests/core/test_alignment_2d.py"},
        "reproducible": True,
        "inputs": [
            {
                "name": "cache",
                "value_id": 1,
                "payload": "inputs/cache.irtensor",
                **metadata(cache_path),
            }
        ],
        "outputs": [
            {
                "name": "cache_out",
                "value_id": 2,
                "payload": "reference/cache_out.irtensor",
                **metadata(out_path),
            }
        ],
        "nodes": [],
        "values": [
            {"id": 1, **metadata(cache_path)},
            {"id": 2, **metadata(out_path)},
        ],
        "requirements": {"dtypes": ["float32"], "max_rank": 1, "features": []},
    }
    (case_dir / "testcase.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def _write_scenario(
    tmp_path: Path, num_steps: int = NUM_STEPS, scenario_id: str = "chain-16x28"
) -> Path:
    root = tmp_path / "scenario"
    (root / "inputs").mkdir(parents=True, exist_ok=True)
    write_array(
        root / "inputs" / "init.irtensor",
        np.array([0.0, 1.0], dtype=np.float32),
    )
    steps = []
    for index in range(num_steps):
        case_rel = f"cases/step-{index}"
        case_dir = root / case_rel
        _write_minimal_testcase(case_dir, f"{scenario_id}-step-{index}")
        # Make each step's reference output distinct so carried state changes.
        cache_out = np.array([float(index + 1), float(index + 2)], dtype=np.float32)
        write_array(case_dir / "reference" / "cache_out.irtensor", cache_out)
        steps.append(
            {
                "id": str(index),
                "testcase": case_rel,
                "bindings": {
                    "inputs": {"cache": "state.kv"},
                    "outputs": {"cache_out": "state.kv"},
                },
            }
        )
    manifest = {
        "format": "inferref-scenario",
        "format_version": "0.1",
        "id": scenario_id,
        "inputs": {"init": {"kind": "tensor"}},
        "state": {"kv": {"kind": "tensor", "init": "scenario.inputs.init"}},
        "steps": steps,
    }
    (root / "scenario.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return root


def _write_adapter(
    tmp_path: Path, *, copy_reference: bool = True
) -> tuple[Path, Path]:
    engine_script = tmp_path / (
        "copy_engine.py" if copy_reference else "wrong_engine.py"
    )
    if copy_reference:
        script = (
            "import sys, shutil\n"
            "from pathlib import Path\n"
            "tc, out = Path(sys.argv[1]), Path(sys.argv[2])\n"
            "out.mkdir(parents=True, exist_ok=True)\n"
            "shutil.copytree(tc / 'reference', out, dirs_exist_ok=True)\n"
        )
    else:
        script = (
            "import sys\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "from inferref.tensor.codec import write_array\n"
            "tc, out = Path(sys.argv[1]), Path(sys.argv[2])\n"
            "out.mkdir(parents=True, exist_ok=True)\n"
            "write_array(out / 'cache_out.irtensor', np.zeros((2,), dtype=np.float32))\n"
        )
    engine_script.write_text(script, encoding="utf-8")
    adapter_path = tmp_path / (
        "adapter.json" if copy_reference else "wrong_adapter.json"
    )
    adapter_path.write_text(
        json.dumps(
            {
                "format": "inferref-engine-adapter",
                "format_version": "0.2",
                "name": "two-d-engine",
                "target_device": "cpu",
                "capabilities": {
                    "device_types": ["cpu"],
                    "dtypes": ["float32"],
                    "max_rank": 4,
                },
                "command": [
                    "{python}",
                    str(engine_script),
                    "{testcase}",
                    "{output}",
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return adapter_path, engine_script


def _layer_boundary_id(inventory, layer_index: int) -> str:
    name = f"TransformerBlock@layers.{layer_index}"
    for boundary in inventory.boundaries:
        if boundary.name == name:
            return boundary.id
    raise AssertionError(f"missing layer boundary {name!r}")


def _boundary_region_id(boundary) -> str:
    metadata = boundary.metadata or {}
    if metadata.get("region_id") is not None:
        return str(metadata["region_id"])
    return boundary.id.split(":", 1)[1]


# -- unit coverage --------------------------------------------------------


def test_boundary_ids_and_temporal_midpoint_search_are_deterministic() -> None:
    assert step_boundary_id("11") == "step:11"
    assert step_region_boundary_id("11", 3) == "step:11|region:3"
    assert step_operator_boundary_id("11", 42) == "step:11|operator:42"

    steps = [str(index) for index in range(NUM_STEPS)]
    first = temporal_midpoint_search(steps)
    assert first.next_probe == "step:8"
    assert first.isolated_step is None
    assert first.to_dict() == temporal_midpoint_search(steps).to_dict()

    # Two-step interval collapses onto the failing step without another probe.
    collapsed = temporal_midpoint_search(
        steps, verified=["step:10"], failing=["step:11"]
    )
    assert collapsed.next_probe is None
    assert collapsed.isolated_step == "11"

    # Verified 8 / failing 12 -> midpoint 10 (rounding up on the 2-step step).
    midpoint = temporal_midpoint_search(steps, verified=["8"], failing=["12"])
    assert midpoint.next_probe == "step:10"

    # Mapping form is accepted and state-filtered.
    mapping = {
        "step:8": "verified",
        "step:12": "failing",
    }
    assert temporal_midpoint_search(steps, verified=mapping, failing=mapping).next_probe == "step:10"


def test_spatial_search_prefixes_step_scope_and_uses_serial_chain() -> None:
    package = _build_layered_package()
    inventory = inventory_boundaries(package)
    probe = spatial_search_at_step(
        inventory,
        "11",
        {"step:11": {"state": "failing"}},
        graph=package.graph,
    )
    layer_14 = inventory.resolve(_layer_boundary_id(inventory, 14))
    assert layer_14 is not None
    assert probe.next_probe == step_region_boundary_id(
        "11", _boundary_region_id(layer_14)
    )
    assert probe.isolated_region is None


def test_state_sha256_and_staleness_helper(tmp_path: Path) -> None:
    state_a = tmp_path / "a.irtensor"
    state_b = tmp_path / "b.irtensor"
    write_array(state_a, np.array([1.0, 2.0], dtype=np.float32))
    write_array(state_b, np.array([3.0, 4.0], dtype=np.float32))
    first = state_sha256(
        inputs={"a": 1, "b": 2},
        state_files={"kv": state_a, "recurrent": state_b},
    )
    reordered = state_sha256(
        inputs={"b": 2, "a": 1},
        state_files={"recurrent": state_b, "kv": state_a},
    )
    assert first == reordered
    write_array(state_a, np.array([9.0, 9.0], dtype=np.float32))
    changed = state_sha256(
        inputs={"a": 1, "b": 2},
        state_files={"kv": state_a, "recurrent": state_b},
    )
    assert changed != first
    assert step_evidence_stale({"state_sha256": first}, changed) is True
    assert step_evidence_stale({"state_sha256": first}, first) is False
    missing = state_sha256(
        inputs={"a": 1},
        state_files={"kv": tmp_path / "missing.irtensor"},
    )
    assert missing != first


def test_minimal_testcase_missing_carried_state_fails_closed(tmp_path: Path) -> None:
    scenario_dir = _write_scenario(tmp_path, num_steps=3, scenario_id="missing-state")
    scenario = load_scenario(scenario_dir)
    # Remove the reference output that step 2 needs to carry state from step 1.
    (scenario_dir / "cases" / "step-1" / "reference" / "cache_out.irtensor").unlink()
    session_root = tmp_path / "session"
    session_root.mkdir()
    plan = build_minimal_testcase_plan(
        scenario,
        "2",
        "region:1",
        session_root=session_root,
        boundary="step:2|region:1",
    )
    assert plan.materialized is False
    assert plan.testcase_path is None
    assert plan.diagnostic is not None
    assert plan.diagnostic["code"] == "alignment_state_missing"
    assert plan.diagnostic["state"] == "kv"
    assert not (session_root / "testcases" / "two_d" / "2" / "region-1").exists()


# -- synthetic 16 x 28 fixture -------------------------------------------


def test_two_d_search_isolates_step_11_layer_19_in_at_most_11_evaluations(
    tmp_path: Path,
) -> None:
    trace_dir = tmp_path / "trace"
    package = _write_trace(trace_dir, _build_layered_package(trace_dir))
    scenario_dir = _write_scenario(tmp_path, NUM_STEPS, "chain-16x28")
    adapter_path, _ = _write_adapter(tmp_path, copy_reference=True)
    store = AlignmentStore.initialize(
        tmp_path / "session",
        trace_path=trace_dir,
        adapter_path=adapter_path,
        scenario_path=scenario_dir,
        required_fixture_kinds=["synthetic"],
    )
    assert session_is_v0_2(store.snapshot) is True
    inventory = inventory_boundaries(package)

    evaluations = 0
    two_d: dict | None = None
    for _ in range(32):
        plan = plan_alignment(
            package, session=store.snapshot, session_root=store.root
        )
        plan_payload = plan.to_dict()
        assert "two_d" in plan_payload
        two_d = plan_payload["two_d"]
        narrowing = compute_narrowing(
            inventory,
            {},
            package_or_graph=package,
            session=store.snapshot,
            session_root=store.root,
        )
        assert narrowing.two_d == two_d
        if two_d["next_probe"] is None:
            break
        probe = two_d["next_probe"]
        evaluations += 1
        if probe.startswith("step:") and "|" not in probe:
            step_id = probe[len("step:") :]
            passed = int(step_id) < FAULT_STEP
            event = "boundary_verified" if passed else "boundary_failed"
            store.commit_event(
                {
                    "event": event,
                    "data": {
                        "boundary": probe,
                        "name": probe,
                        "boundary_metadata": {"step": step_id},
                    },
                }
            )
        else:
            step_part, scope = probe.split("|", 1)
            assert step_part == "step:11"
            boundary = inventory.resolve(scope)
            assert boundary is not None
            layer_index = int(boundary.name.rsplit(".", 1)[1])
            passed = layer_index < FAULT_LAYER
            event = "boundary_verified" if passed else "boundary_failed"
            store.commit_event(
                {
                    "event": event,
                    "data": {
                        "boundary": probe,
                        "name": probe,
                        "boundary_metadata": {
                            "step": "11",
                            "region": scope,
                        },
                    },
                }
            )
    else:
        raise AssertionError("2D search did not terminate")

    assert two_d is not None
    assert two_d["phase"] == "isolated"
    assert two_d["isolated_step"] == "11"
    fault_boundary = inventory.resolve(_layer_boundary_id(inventory, FAULT_LAYER))
    assert fault_boundary is not None
    assert two_d["isolated_region"] == f"region:{_boundary_region_id(fault_boundary)}"
    assert evaluations <= 11
    assert evaluations == 9
    assert two_d["boundary_evaluations"] == evaluations

    minimal = two_d["minimal_testcase"]
    assert minimal is not None
    assert minimal["step"] == "11"
    assert minimal["region"] == two_d["isolated_region"]
    assert minimal["materialized"] is False
    assert not (store.root / "testcases" / "two_d").exists()
    materialized = build_minimal_testcase_plan(
        load_scenario(scenario_dir),
        "11",
        two_d["isolated_region"],
        session_root=store.root,
        boundary=minimal.get("boundary"),
    )
    assert materialized.materialized is True
    assert materialized.testcase_path is not None
    assert materialized.state_sha256 is not None
    materialized_dir = store.root / materialized.testcase_path
    assert (materialized_dir / "testcase.json").is_file()
    step_10_reference = (
        scenario_dir / "cases" / "step-10" / "reference" / "cache_out.irtensor"
    )
    assert (
        materialized_dir / "inputs" / "cache.irtensor"
    ).read_bytes() == step_10_reference.read_bytes()
    assert materialized.state_inputs["cache"]["state"] == "kv"
    assert materialized.state_inputs["cache"]["from_step"] == "10"
    assert materialized.state_sha256

    # Re-materializing with changed carried state keeps the old content-addressed
    # testcase and creates a distinct directory instead of overwriting it.
    write_array(
        scenario_dir / "cases" / "step-10" / "reference" / "cache_out.irtensor",
        np.array([7.0, 8.0], dtype=np.float32),
    )
    second = build_minimal_testcase_plan(
        load_scenario(scenario_dir),
        "11",
        two_d["isolated_region"],
        session_root=store.root,
    )
    assert second.materialized is True
    assert second.testcase_path is not None
    assert second.testcase_path != materialized.testcase_path
    assert (store.root / materialized.testcase_path).is_dir()
    assert (store.root / second.testcase_path).is_dir()

    # A changed carried state digest makes the old step evidence stale.
    assert (
        step_evidence_stale(
            {"state_sha256": materialized.state_sha256}, "0" * 64
        )
        is True
    )


def test_minimal_testcase_invalid_carried_state_fails_closed(tmp_path: Path) -> None:
    scenario_dir = _write_scenario(tmp_path, num_steps=3, scenario_id="bad-state")
    step_one = scenario_dir / "cases" / "step-1"
    bad_payload = write_array(
        step_one / "reference" / "cache_out.irtensor",
        np.array([1.0, 2.0, 3.0], dtype=np.float32),
    )
    bad_meta = codec.read(bad_payload).to_metadata()
    manifest_path = step_one / "testcase.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["outputs"][0].update(bad_meta)
    for value in manifest["values"]:
        if value["id"] == 2:
            value.update(bad_meta)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    plan = build_minimal_testcase_plan(
        load_scenario(scenario_dir),
        "2",
        "region:1",
        session_root=tmp_path / "session",
    )
    assert plan.materialized is False
    assert plan.testcase_path is None
    assert plan.diagnostic is not None
    assert plan.diagnostic["code"] == "alignment_state_invalid"


def test_alignment_plan_rejects_scenario_outside_access_policy(tmp_path: Path) -> None:
    trace_dir = tmp_path / "trace"
    _write_trace(trace_dir, _build_layered_package(trace_dir, num_layers=2))
    scenario_dir = _write_scenario(tmp_path, num_steps=3, scenario_id="policy-scenario")
    adapter_path, _ = _write_adapter(tmp_path, copy_reference=True)
    session_dir = tmp_path / "policy-session"
    store = AlignmentStore.initialize(
        session_dir,
        trace_path=trace_dir,
        adapter_path=adapter_path,
        scenario_path=scenario_dir,
        required_fixture_kinds=["synthetic"],
    )

    def deny(path, kind):
        if str(path) == str(scenario_dir.resolve()):
            raise ValueError("outside configured allowed roots")
        return path

    response = alignment_plan(session_dir=store.root, access_policy=deny)
    assert response.status == "error"
    assert response.diagnostics[0]["code"] == "path_not_allowed"


def test_minimal_testcase_slug_cannot_escape_session_root(tmp_path: Path) -> None:
    scenario_dir = _write_scenario(tmp_path, num_steps=3, scenario_id="slug-scenario")
    root = tmp_path / "session"
    plan = build_minimal_testcase_plan(
        load_scenario(scenario_dir), "2", "..", session_root=root
    )
    assert plan.materialized is True
    assert plan.testcase_path is not None
    assert ".." not in plan.testcase_path.split("/")
    assert (root / plan.testcase_path).is_dir()


def test_v01_plan_and_narrow_do_not_emit_two_d(tmp_path: Path) -> None:
    trace_dir = tmp_path / "trace"
    package = _write_trace(trace_dir, _build_layered_package(trace_dir, num_layers=2))
    plan = plan_alignment(package, session={"format_version": "0.1", "boundaries": {}})
    assert "two_d" not in plan.to_dict()
    inventory = inventory_boundaries(package)
    narrowing = compute_narrowing(
        inventory, {}, package_or_graph=package
    )
    assert "two_d" not in narrowing.to_dict()


# -- entry points ---------------------------------------------------------


def test_service_and_cli_accept_scenario_and_dispatch_v02_narrowing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    trace_dir = tmp_path / "trace"
    _write_trace(trace_dir, _build_layered_package(trace_dir, num_layers=2))
    scenario_dir = _write_scenario(tmp_path, num_steps=3, scenario_id="service-scenario")
    adapter_path, _ = _write_adapter(tmp_path, copy_reference=True)

    session_dir = tmp_path / "service-session"
    resp = alignment_init(
        trace_dir,
        adapter_path,
        session_dir=session_dir,
        scenario=scenario_dir,
        name="two-d",
    )
    assert resp.status == "pass"
    assert resp.data["format_version"] == "0.2"
    assert resp.data["session_version"] == "0.2"
    assert resp.data["scenario"]["path"] == str(scenario_dir.resolve())

    plan_resp = alignment_plan(session_dir)
    assert plan_resp.status == "ok"
    assert plan_resp.data["two_d"]["phase"] == "temporal"
    assert plan_resp.data["two_d"]["next_probe"] == "step:1"
    assert plan_resp.data["recommended_boundary"] == "step:1"

    narrow_resp = alignment_narrow(session_dir)
    assert narrow_resp.status == "ok"
    assert "narrowing" in narrow_resp.data
    assert "classification" in narrow_resp.data
    assert narrow_resp.data["two_d"]["next_probe"] == "step:1"

    cli_session = tmp_path / "cli-session"
    assert (
        main(
            [
                "align",
                "init",
                str(trace_dir),
                str(adapter_path),
                "--dir",
                str(cli_session),
                "--scenario",
                str(scenario_dir),
                "--json",
            ]
        )
        == 0
    )
    init_payload = json.loads(capsys.readouterr().out)
    assert init_payload["session_version"] == "0.2"
    assert init_payload["scenario"]["path"] == str(scenario_dir.resolve())

    assert main(["align", "plan", str(cli_session), "--json"]) == 0
    plan_payload = json.loads(capsys.readouterr().out)
    assert plan_payload["two_d"]["next_probe"] == "step:1"

    assert main(["align", "narrow", str(cli_session), "--json"]) == 0
    narrow_payload = json.loads(capsys.readouterr().out)
    assert narrow_payload["two_d"]["next_probe"] == "step:1"
    assert "narrowing" in narrow_payload
    assert "classification" in narrow_payload


def test_runner_executes_scenario_step_boundary_and_records_state_evidence(
    tmp_path: Path,
) -> None:
    trace_dir = tmp_path / "trace"
    package = _write_trace(trace_dir, _build_layered_package(trace_dir, num_layers=2))
    scenario_dir = _write_scenario(tmp_path, num_steps=3, scenario_id="runner-scenario")
    adapter_path, _ = _write_adapter(tmp_path, copy_reference=True)
    store = AlignmentStore.initialize(
        tmp_path / "runner-session",
        trace_path=trace_dir,
        adapter_path=adapter_path,
        scenario_path=scenario_dir,
        required_fixture_kinds=["synthetic"],
    )
    adapter = EngineAdapter.load(adapter_path)
    runner = AlignmentRunner(store, package, adapter)

    results = runner.run(boundary_ids=["step:1"], fixture_kind="synthetic")
    assert len(results) == 1
    assert results[0].status == "pass"
    assert results[0].evidence is not None
    assert results[0].evidence.extensions["two_d"]["step"] == "1"
    assert results[0].evidence.extensions["two_d"]["state_sha256"]
    entry = store.snapshot.boundaries["step:1"]
    assert entry["state"] == "verified"
    assert entry["step"] == "1"
    assert entry["state_sha256"]

    # A wrong engine produces a failing step boundary and records state/evidence.
    wrong_adapter_path, _ = _write_adapter(tmp_path, copy_reference=False)
    failing_store = AlignmentStore.initialize(
        tmp_path / "runner-failing-session",
        trace_path=trace_dir,
        adapter_path=wrong_adapter_path,
        scenario_path=scenario_dir,
        required_fixture_kinds=["synthetic"],
    )
    failing_runner = AlignmentRunner(
        failing_store, package, EngineAdapter.load(wrong_adapter_path)
    )
    failing_results = failing_runner.run(
        boundary_ids=["step:1"], fixture_kind="synthetic"
    )
    assert failing_results[0].status == "fail"
    assert failing_store.snapshot.boundaries["step:1"]["state"] == "failing"
    assert failing_store.snapshot.boundaries["step:1"]["state_sha256"]

    # Corrupted/missing carried state fails closed with a structured diagnostic.
    (scenario_dir / "cases" / "step-0" / "reference" / "cache_out.irtensor").unlink()
    error_results = runner.run(boundary_ids=["step:1"], fixture_kind="synthetic")
    assert error_results[0].status == "error"
    assert error_results[0].execution is not None
    assert error_results[0].execution["diagnostic"]["code"] == "alignment_scenario_invalid"
    assert store.snapshot.boundaries["step:1"]["state"] == "blocked"


def test_runner_executes_step_scoped_spatial_boundary(tmp_path: Path) -> None:
    trace_dir = tmp_path / "trace"
    package = _write_trace(trace_dir, _build_layered_package(trace_dir, num_layers=2))
    scenario_dir = _write_scenario(tmp_path, num_steps=3, scenario_id="spatial-runner")
    adapter_path, _ = _write_adapter(tmp_path, copy_reference=True)
    store = AlignmentStore.initialize(
        tmp_path / "spatial-session",
        trace_path=trace_dir,
        adapter_path=adapter_path,
        scenario_path=scenario_dir,
        required_fixture_kinds=["synthetic"],
    )
    runner = AlignmentRunner(store, package, EngineAdapter.load(adapter_path))
    results = runner.run(
        boundary_ids=["step:1|region:0"], fixture_kind="synthetic"
    )
    assert len(results) == 1
    assert results[0].status == "pass"
    assert results[0].boundary == "step:1|region:0"
    assert results[0].evidence is not None
    assert results[0].evidence.extensions["two_d"]["region"] == "0"
