"""Service and MCP coverage for the high-level ``verify_patch`` loop (0.13 M5.3)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from inferref.agent.service import alignment_init, alignment_run, verify_patch
from inferref.alignment.boundaries import inventory_boundaries
from inferref.alignment.store import AlignmentStore
from inferref.alignment.verify import (
    resolve_active_failing_boundary,
    select_verify_boundaries,
)
from inferref.ir.graph import Graph
from inferref.ir.manifest import Manifest
from inferref.ir.module import ModuleRecord
from inferref.ir.operator import OperatorRecord
from inferref.ir.package import TracePackage
from inferref.ir.region import RegionRecord
from inferref.ir.tensor_value import CaptureInfo, TensorValueRecord
from inferref.ir.values import TensorRef
from inferref.tensor.codec import write_array


def _make_trace(root: Path) -> TracePackage:
    payloads = root / "payloads"
    payloads.mkdir(parents=True, exist_ok=True)
    write_array(payloads / "v1.irtensor", np.array([1.0, 2.0], dtype=np.float32))
    write_array(payloads / "v2.irtensor", np.array([2.0, 4.0], dtype=np.float32))
    write_array(payloads / "v3.irtensor", np.array([4.0, 8.0], dtype=np.float32))
    write_array(payloads / "v4.irtensor", np.array([8.0, 16.0], dtype=np.float32))

    graph = Graph()
    graph.values = [
        TensorValueRecord(
            id=1,
            shape=(2,),
            stride=(1,),
            dtype="float32",
            capture=CaptureInfo(mode="full", payload="payloads/v1.irtensor"),
        ),
        TensorValueRecord(
            id=2,
            shape=(2,),
            stride=(1,),
            dtype="float32",
            producer=10,
            capture=CaptureInfo(mode="full", payload="payloads/v2.irtensor"),
        ),
        TensorValueRecord(
            id=3,
            shape=(2,),
            stride=(1,),
            dtype="float32",
            producer=20,
            capture=CaptureInfo(mode="full", payload="payloads/v3.irtensor"),
        ),
        TensorValueRecord(
            id=4,
            shape=(2,),
            stride=(1,),
            dtype="float32",
            producer=30,
            capture=CaptureInfo(mode="full", payload="payloads/v4.irtensor"),
        ),
    ]
    graph.operators = [
        OperatorRecord(
            id=10,
            execution_index=0,
            op="double",
            result=TensorRef(2),
            positional_args=(TensorRef(1),),
            module_stack=(100,),
        ),
        OperatorRecord(
            id=20,
            execution_index=1,
            op="double",
            result=TensorRef(3),
            positional_args=(TensorRef(2),),
            module_stack=(100,),
        ),
        OperatorRecord(
            id=30,
            execution_index=2,
            op="cast",
            result=TensorRef(4),
            positional_args=(TensorRef(3),),
            module_stack=(100,),
        ),
    ]
    graph.reindex()
    pkg = TracePackage(
        manifest=Manifest(),
        graph=graph,
        modules=[ModuleRecord(id=100, path="model")],
        regions=[
            RegionRecord(
                id=1, name="first_step", node_ids=(10,), inputs=(1,), outputs=(2,)
            ),
            RegionRecord(
                id=2, name="second_step", node_ids=(20,), inputs=(2,), outputs=(3,)
            ),
            RegionRecord(
                id=3, name="third_step", node_ids=(30,), inputs=(3,), outputs=(4,)
            ),
        ],
        root=root,
    )
    pkg.save(root)
    return pkg


PERTURB_ENGINE = """\
import shutil
import struct
import sys
from pathlib import Path

tc, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
shutil.copytree(tc / "reference", out, dirs_exist_ok=True)
for tensor in sorted(out.glob("*.irtensor")):
    data = bytearray(tensor.read_bytes())
    header_size = int.from_bytes(data[6:8], "little")
    value = struct.unpack_from("<f", data, header_size)[0]
    struct.pack_into("<f", data, header_size, value + 1.0)
    tensor.write_bytes(data)
"""


BINARY_AWARE_ENGINE = """\
import shutil
import struct
import sys
from pathlib import Path

adapter_dir = Path(__file__).resolve().parent
binary = adapter_dir / "build" / "engine.bin"
mode = binary.read_bytes() if binary.is_file() else b""
tc, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
shutil.copytree(tc / "reference", out, dirs_exist_ok=True)
if mode == b"v1":
    for tensor in sorted(out.glob("*.irtensor")):
        data = bytearray(tensor.read_bytes())
        header_size = int.from_bytes(data[6:8], "little")
        value = struct.unpack_from("<f", data, header_size)[0]
        struct.pack_into("<f", data, header_size, value + 1.0)
        tensor.write_bytes(data)
"""


MARKER_ENGINE = """\
import shutil
import struct
import sys
from pathlib import Path

adapter_dir = Path(__file__).resolve().parent
(adapter_dir / "launched.txt").write_text("launched", encoding="utf-8")
tc, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
shutil.copytree(tc / "reference", out, dirs_exist_ok=True)
for tensor in sorted(out.glob("*.irtensor")):
    data = bytearray(tensor.read_bytes())
    header_size = int.from_bytes(data[6:8], "little")
    value = struct.unpack_from("<f", data, header_size)[0]
    struct.pack_into("<f", data, header_size, value + 1.0)
    tensor.write_bytes(data)
"""


SCENARIO_ENGINE = """\
import json
import shutil
import struct
import sys
from pathlib import Path

adapter_dir = Path(__file__).resolve().parent
control = json.loads((adapter_dir / "control.json").read_text(encoding="utf-8"))
tc, out = Path(sys.argv[1]), Path(sys.argv[2])
manifest = json.loads((tc / "testcase.json").read_text(encoding="utf-8"))
name = manifest.get("name", "")
step = name.rsplit("-", 1)[-1]
mode = control.get(step, "pass")
out.mkdir(parents=True, exist_ok=True)
shutil.copytree(tc / "reference", out, dirs_exist_ok=True)
if mode == "zero":
    for tensor in sorted(out.glob("*.irtensor")):
        data = bytearray(tensor.read_bytes())
        header_size = int.from_bytes(data[6:8], "little")
        for offset in range(header_size, len(data), 4):
            struct.pack_into("<f", data, offset, 0.0)
        tensor.write_bytes(data)
"""


FAKE_BATCH_BRIDGE = """\
import json
import os
import shutil
import struct
import sys
from pathlib import Path

LOG = Path(os.environ["FAKE_LAUNCH_LOG"])
MODE_FILE = Path(__file__).resolve().parent / "mode.txt"


def note(line):
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\\n")


def run_item(testcase, output):
    name = json.loads((testcase / "testcase.json").read_text(encoding="utf-8")).get("name", "")
    output.mkdir(parents=True, exist_ok=True)
    shutil.copytree(testcase / "reference", output, dirs_exist_ok=True)
    mode = MODE_FILE.read_text(encoding="utf-8").strip() if MODE_FILE.is_file() else "pass"
    if mode == "fail":
        for tensor in sorted(output.glob("*.irtensor")):
            data = bytearray(tensor.read_bytes())
            header_size = int.from_bytes(data[6:8], "little")
            value = struct.unpack_from("<f", data, header_size)[0]
            struct.pack_into("<f", data, header_size, value + 1.0)
            tensor.write_bytes(data)
    return name, True


def run_batch(manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    note("batch:%d" % len(manifest["items"]))
    items = []
    failed = 0
    for item in manifest["items"]:
        name, passed = run_item(Path(item["testcase_dir"]), Path(item["output_dir"]))
        failed += 0 if passed else 1
        items.append(
            {
                "id": item["id"],
                "status": "passed" if passed else "failed",
                "exit_code": 0 if passed else 4,
                "testcase_dir": item["testcase_dir"],
                "output_dir": item["output_dir"],
                "error": None if passed else "fake engine rejected " + name,
            }
        )
    document = {
        "format": "inferref-batch-results",
        "format_version": "1.0",
        "items": items,
        "counts": {
            "total": len(items),
            "passed": len(items) - failed,
            "failed": failed,
        },
    }
    (manifest_path.parent / "batch-results.json").write_text(
        json.dumps(document), encoding="utf-8"
    )
    return 1 if failed else 0


def main(argv):
    if "--batch-manifest" in argv:
        raise SystemExit(run_batch(Path(argv[argv.index("--batch-manifest") + 1])))
    note("sequential")
    _, passed = run_item(
        Path(os.environ["INFERREF_TESTCASE"]), Path(os.environ["INFERREF_OUTPUT"])
    )
    raise SystemExit(0 if passed else 4)


main(sys.argv[1:])
"""


def _capabilities(*, features: list[str] | None = None) -> dict[str, object]:
    return {
        "device_types": ["cpu"],
        "dtypes": ["float32"],
        "max_rank": 4,
        "features": list(features or ()),
    }


def _write_adapter(
    root: Path,
    *,
    name: str = "adapter.json",
    format_version: str = "0.3",
    command: list[str],
    capabilities: dict[str, object] | None = None,
    binary_paths: list[str] | None = None,
    build: dict[str, object] | None = None,
    environment: dict[str, str] | None = None,
    max_output_chars: int | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    document: dict[str, object] = {
        "format": "inferref-engine-adapter",
        "format_version": format_version,
        "name": "verify-patch-engine",
        "target_device": "cpu",
        "capabilities": capabilities or _capabilities(),
        "command": command,
    }
    if environment:
        document["environment"] = environment
    if binary_paths is not None:
        document["binary_paths"] = binary_paths
    if build is not None:
        document["build"] = build
    if max_output_chars is not None:
        document["max_output_chars"] = max_output_chars
    path = root / name
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")
    return path


def _binary_adapter(
    tmp_path: Path,
    *,
    root_name: str = "binary-adapter",
    include_build: bool = True,
) -> tuple[Path, Path]:
    root = tmp_path / root_name
    (root / "build").mkdir(parents=True, exist_ok=True)
    (root / "build" / "engine.bin").write_bytes(b"v1")
    engine_script = root / "engine.py"
    engine_script.write_text(BINARY_AWARE_ENGINE, encoding="utf-8")
    build = None
    if include_build:
        build = {
            "argv": [
                "{python}",
                "-c",
                "from pathlib import Path; Path('engine.bin').write_bytes(b'v2')",
            ],
            "cwd": "build",
        }
    adapter_path = _write_adapter(
        root,
        command=["{python}", str(engine_script), "{testcase}", "{output}"],
        binary_paths=["build/engine.bin"],
        build=build,
    )
    return adapter_path, root


def _failing_v01_session(
    tmp_path: Path,
    adapter_path: Path,
    *,
    trace_dir: Path | None = None,
    session_name: str = "session",
    boundary: str = "region:2",
) -> Path:
    trace = trace_dir or tmp_path / "trace"
    if not (trace / "trace.json").is_file():
        _make_trace(trace)
    session_dir = tmp_path / session_name
    init = alignment_init(trace, adapter_path, session_dir=session_dir, name=session_name)
    assert init.status == "pass", init.diagnostics
    run = alignment_run(session_dir, adapter_path, limit=1, boundary_ids=[boundary])
    assert run.status == "fail", run.diagnostics
    return session_dir


def _write_minimal_testcase(case_dir: Path, name: str) -> None:
    (case_dir / "inputs").mkdir(parents=True, exist_ok=True)
    (case_dir / "reference").mkdir(parents=True, exist_ok=True)
    cache_path = case_dir / "inputs" / "cache.irtensor"
    out_path = case_dir / "reference" / "cache_out.irtensor"
    write_array(cache_path, np.array([0.0, 1.0], dtype=np.float32))
    write_array(out_path, np.array([1.0, 2.0], dtype=np.float32))

    def meta(path: Path) -> dict[str, object]:
        from inferref.tensor import codec

        return codec.read(path).to_metadata()

    manifest = {
        "format": "inferref-testcase",
        "format_version": "0.2",
        "name": name,
        "origin": {"generator": "tests/agent/test_mcp_verify_patch.py"},
        "reproducible": True,
        "inputs": [
            {
                "name": "cache",
                "value_id": 1,
                "payload": "inputs/cache.irtensor",
                **meta(cache_path),
            }
        ],
        "outputs": [
            {
                "name": "cache_out",
                "value_id": 2,
                "payload": "reference/cache_out.irtensor",
                **meta(out_path),
            }
        ],
        "nodes": [],
        "values": [
            {"id": 1, **meta(cache_path)},
            {"id": 2, **meta(out_path)},
        ],
        "requirements": {"dtypes": ["float32"], "max_rank": 1, "features": []},
    }
    (case_dir / "testcase.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def _write_scenario(tmp_path: Path, num_steps: int = 3) -> Path:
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
        _write_minimal_testcase(case_dir, f"scenario-step-{index}")
        write_array(
            case_dir / "reference" / "cache_out.irtensor",
            np.array([float(index + 1), float(index + 2)], dtype=np.float32),
        )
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
        "id": "verify-patch-scenario",
        "inputs": {"init": {"kind": "tensor"}},
        "state": {"kv": {"kind": "tensor", "init": "scenario.inputs.init"}},
        "steps": steps,
    }
    (root / "scenario.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return root


def test_spatial_failing_boundary_is_preferred_and_module_parents_filtered(
    tmp_path: Path,
) -> None:
    package = _make_trace(tmp_path / "trace")
    inventory = inventory_boundaries(package)
    snapshot = SimpleNamespace(
        boundaries={
            "step:1": {"state": "failing"},
            "step:1|region:2": {"state": "failing"},
        },
        narrowing={},
        scenario=None,
    )
    assert resolve_active_failing_boundary(snapshot, inventory) == "step:1|region:2"
    selected = select_verify_boundaries(
        snapshot, inventory, "step:1|region:2", include_neighbors=True
    )
    assert selected == ["step:1|region:2"]
    assert not any("module:" in item for item in selected)


def test_unchanged_binary_reports_false_and_warning(tmp_path: Path) -> None:
    adapter_path, _ = _binary_adapter(tmp_path)
    session_dir = _failing_v01_session(tmp_path, adapter_path)

    response = verify_patch(session_dir, rebuild=False, include_neighbors=False)

    assert response.operation == "verify_patch"
    assert response.status == "fail"
    assert response.data["binary_changed"] is False
    assert response.data["warning"]
    assert "unchanged" in response.data["warning"]
    assert response.data["previous_status"] == "fail"
    assert response.data["current_status"] == "fail"
    assert response.data["max_abs_error_before"] == 1.0
    assert response.data["max_abs_error_after"] == 1.0
    assert response.data["error_ratio"] == 1.0
    assert response.data["first_failure_moved"] is False
    assert response.data["neighbor_results"] == []
    assert response.data["regressions"] == []
    assert "build" not in response.data


def test_rebuild_changes_fingerprint_and_clears_failure(tmp_path: Path) -> None:
    adapter_path, adapter_root = _binary_adapter(tmp_path)
    session_dir = _failing_v01_session(tmp_path, adapter_path)
    before = AlignmentStore.load(session_dir)
    before_revision = next(
        evidence.provenance["engine_identity"]["revision"]
        for evidence in before.evidence.values()
        if evidence.type == "numerical_comparison"
    )

    response = verify_patch(session_dir, rebuild=True, include_neighbors=False)

    assert response.status == "pass"
    assert response.data["binary_changed"] is True
    assert response.data["warning"] is None
    assert response.data["previous_status"] == "fail"
    assert response.data["current_status"] == "pass"
    assert response.data["max_abs_error_before"] == 1.0
    assert response.data["max_abs_error_after"] == 0.0
    assert response.data["error_ratio"] == 0.0
    assert response.data["first_failure_moved"] is False
    assert response.data["build"]["status"] == "ok"
    assert response.data["engine_identity"]["revision"] != before_revision
    assert (adapter_root / "build" / "engine.bin").read_bytes() == b"v2"

    # Once the active failure is verified, a repeated call has no active failure.
    repeated = verify_patch(session_dir, rebuild=False, include_neighbors=False)
    assert repeated.status == "error"
    assert repeated.diagnostics[0]["code"] == "invalid_request"


def test_build_failure_returns_bounded_error_without_engine_launch(
    tmp_path: Path,
) -> None:
    root = tmp_path / "failing-build"
    (root / "build").mkdir(parents=True, exist_ok=True)
    (root / "build" / "engine.bin").write_bytes(b"v1")
    engine_script = root / "engine.py"
    engine_script.write_text(MARKER_ENGINE, encoding="utf-8")
    adapter_path = _write_adapter(
        root,
        command=["{python}", str(engine_script), "{testcase}", "{output}"],
        binary_paths=["build/engine.bin"],
        build={
            "argv": [
                "{python}",
                "-c",
                (
                    "import sys; sys.stdout.write('O' * 5000); "
                    "sys.stderr.write('E' * 5000); raise SystemExit(3)"
                ),
            ]
        },
        max_output_chars=1024,
    )
    session_dir = _failing_v01_session(tmp_path, adapter_path)
    marker = root / "launched.txt"
    assert marker.is_file()
    marker.unlink()

    response = verify_patch(session_dir, rebuild=True, include_neighbors=False)

    assert response.status == "error"
    assert response.diagnostics[0]["code"] == "build_failed"
    assert response.data["build"]["status"] == "failed"
    assert response.data["exit_code"] == 3
    assert len(response.data["stdout"]) <= 1024
    assert len(response.data["stderr"]) <= 1024
    assert "truncated" in response.data["stdout"]
    assert "truncated" in response.data["stderr"]
    assert not marker.exists()
    assert (root / "build" / "engine.bin").read_bytes() == b"v1"


def test_missing_build_with_rebuild_returns_error_without_launch(
    tmp_path: Path,
) -> None:
    adapter_path, adapter_root = _binary_adapter(
        tmp_path, root_name="no-build", include_build=False
    )
    session_dir = _failing_v01_session(tmp_path, adapter_path)
    evidence_before = len(AlignmentStore.load(session_dir).evidence)

    response = verify_patch(session_dir, rebuild=True, include_neighbors=False)

    assert response.status == "error"
    assert response.diagnostics[0]["code"] == "invalid_request"
    assert "build" in response.diagnostics[0]["message"]
    assert len(AlignmentStore.load(session_dir).evidence) == evidence_before
    assert (adapter_root / "build" / "engine.bin").read_bytes() == b"v1"


def test_no_active_failure_returns_invalid_request(tmp_path: Path) -> None:
    root = tmp_path / "no-failure-adapter"
    root.mkdir()
    engine_script = root / "engine.py"
    engine_script.write_text(
        "import shutil, sys; from pathlib import Path; "
        "shutil.copytree(Path(sys.argv[1]) / 'reference', Path(sys.argv[2]), "
        "dirs_exist_ok=True)",
        encoding="utf-8",
    )
    adapter_path = _write_adapter(
        root,
        command=["{python}", str(engine_script), "{testcase}", "{output}"],
    )
    trace_dir = tmp_path / "trace"
    _make_trace(trace_dir)
    session_dir = tmp_path / "empty-session"
    init = alignment_init(
        trace_dir, adapter_path, session_dir=session_dir, name="empty"
    )
    assert init.status == "pass"

    response = verify_patch(session_dir)

    assert response.status == "error"
    assert response.diagnostics[0]["code"] == "invalid_request"
    assert "no active failing" in response.diagnostics[0]["message"]


def test_neighbor_regressions_and_error_delta_on_scenario_steps(
    tmp_path: Path,
) -> None:
    trace_dir = tmp_path / "trace"
    _make_trace(trace_dir)
    scenario_dir = _write_scenario(tmp_path, num_steps=3)
    adapter_root = tmp_path / "scenario-adapter"
    adapter_root.mkdir()
    engine_script = adapter_root / "engine.py"
    engine_script.write_text(SCENARIO_ENGINE, encoding="utf-8")
    adapter_path = _write_adapter(
        adapter_root,
        format_version="0.2",
        command=["{python}", str(engine_script), "{testcase}", "{output}"],
    )
    control = adapter_root / "control.json"
    control.write_text(
        json.dumps({"0": "pass", "1": "zero", "2": "pass"}), encoding="utf-8"
    )
    session_dir = tmp_path / "scenario-session"
    init = alignment_init(
        trace_dir,
        adapter_path,
        session_dir=session_dir,
        scenario=scenario_dir,
        name="scenario",
    )
    assert init.status == "pass"
    assert init.data["session_version"] == "0.2"

    initial = alignment_run(
        session_dir,
        adapter_path,
        limit=3,
        boundary_ids=["step:0", "step:1", "step:2"],
        continue_on_fail=True,
    )
    assert [item["status"] for item in initial.data["results"]] == [
        "pass",
        "fail",
        "pass",
    ]

    control.write_text(
        json.dumps({"0": "pass", "1": "pass", "2": "zero"}), encoding="utf-8"
    )
    response = verify_patch(session_dir, include_neighbors=True)

    assert response.status == "pass"
    assert response.data["boundary"] == "step:1"
    assert response.data["previous_status"] == "fail"
    assert response.data["current_status"] == "pass"
    assert response.data["max_abs_error_before"] == 3.0
    assert response.data["max_abs_error_after"] == 0.0
    assert response.data["error_ratio"] == 0.0
    assert response.data["first_failure_moved"] is True
    assert response.data["neighbor_results"] == [
        {"boundary": "step:0", "status": "pass"},
        {"boundary": "step:2", "status": "fail"},
    ]
    assert response.data["regressions"] == [
        {
            "boundary": "step:2",
            "previous_status": "pass",
            "current_status": "fail",
        }
    ]


def test_batch_adapter_runs_failing_boundary_and_neighbors_in_one_launch(
    tmp_path: Path,
) -> None:
    trace_dir = tmp_path / "trace"
    _make_trace(trace_dir)
    adapter_root = tmp_path / "batch-adapter"
    adapter_root.mkdir()
    bridge = adapter_root / "bridge.py"
    bridge.write_text(FAKE_BATCH_BRIDGE, encoding="utf-8")
    mode = adapter_root / "mode.txt"
    mode.write_text("fail", encoding="utf-8")
    log = tmp_path / "launches.txt"
    adapter_path = _write_adapter(
        adapter_root,
        format_version="0.2",
        command=["{python}", str(bridge)],
        capabilities=_capabilities(features=["batch_execution"]),
        environment={"FAKE_LAUNCH_LOG": str(log)},
    )
    session_dir = tmp_path / "batch-session"
    init = alignment_init(
        trace_dir, adapter_path, session_dir=session_dir, name="batch"
    )
    assert init.status == "pass"
    initial = alignment_run(
        session_dir,
        adapter_path,
        limit=1,
        boundary_ids=["module:100"],
    )
    assert initial.status == "fail"
    assert log.read_text(encoding="utf-8").splitlines() == ["sequential"]

    mode.write_text("pass", encoding="utf-8")
    response = verify_patch(session_dir, include_neighbors=True)

    assert response.status == "pass"
    assert response.data["current_status"] == "pass"
    assert [item["boundary"] for item in response.data["neighbor_results"]] == [
        "region:1",
        "region:2",
        "region:3",
    ]
    assert all(
        item["status"] == "pass" for item in response.data["neighbor_results"]
    )
    assert response.data["regressions"] == []
    launches = log.read_text(encoding="utf-8").splitlines()
    assert [line for line in launches if line.startswith("batch:")] == ["batch:4"]
    assert launches == ["sequential", "batch:4"]


def test_mcp_verify_patch_registration_and_path_policy(tmp_path: Path) -> None:
    pytest.importorskip("mcp")
    import asyncio

    from mcp import Client

    from inferref.agent.mcp_server import create_server

    adapter_path, _ = _binary_adapter(tmp_path)
    session_dir = _failing_v01_session(tmp_path, adapter_path)
    outside = tmp_path.parent / "outside_verify_patch_session"

    async def exercise() -> None:
        async with Client(
            create_server(read_roots=[tmp_path], write_roots=[tmp_path])
        ) as client:
            tools = await client.list_tools()
            tool_names = {tool.name for tool in tools.tools}
            assert "inferref_verify_patch" in tool_names

            capabilities = await client.call_tool("inferref_capabilities", {})
            payload = capabilities.structured_content
            assert "verify_patch" in {
                item["name"] for item in payload["data"]["operations"]
            }
            assert "inferref_verify_patch" in payload["data"]["mcp_tools"]

            denied = await client.call_tool(
                "inferref_verify_patch", {"session": str(outside)}
            )
            denied_payload = denied.structured_content
            assert denied_payload["status"] == "error"
            assert denied_payload["diagnostics"][0]["code"] == "path_not_allowed"

            result = await client.call_tool(
                "inferref_verify_patch",
                {
                    "session": str(session_dir),
                    "rebuild": False,
                    "include_neighbors": False,
                },
            )
            result_payload = result.structured_content
            assert result_payload["operation"] == "verify_patch"
            assert result_payload["status"] == "fail"
            assert result_payload["data"]["binary_changed"] is False
            assert result_payload["data"]["warning"]

    asyncio.run(exercise())


def test_adapter_digest_mismatch_is_rejected(tmp_path: Path) -> None:
    adapter_path, _ = _binary_adapter(tmp_path)
    session_dir = _failing_v01_session(tmp_path, adapter_path)
    # Rewriting the adapter definition changes its pinned digest.
    document = json.loads(adapter_path.read_text(encoding="utf-8"))
    document["name"] = "different-name"
    adapter_path.write_text(json.dumps(document), encoding="utf-8")

    response = verify_patch(session_dir, include_neighbors=False)

    assert response.status == "error"
    assert response.diagnostics[0]["code"] == "adapter_digest_mismatch"


def test_verify_patch_applies_access_and_build_policies(tmp_path: Path) -> None:
    adapter_path, adapter_root = _binary_adapter(tmp_path)
    session_dir = _failing_v01_session(tmp_path, adapter_path)

    def deny_adapter(path: object, kind: str) -> object:
        if kind == "adapter":
            raise ValueError("outside configured allowed roots")
        return path

    denied = verify_patch(
        session_dir, include_neighbors=False, access_policy=deny_adapter
    )
    assert denied.status == "error"
    assert denied.diagnostics[0]["code"] == "path_not_allowed"

    def deny_build(path: object, kind: str) -> object:
        raise ValueError(f"write denied: {kind}")

    denied_build = verify_patch(
        session_dir,
        rebuild=True,
        include_neighbors=False,
        build_policy=deny_build,
    )
    assert denied_build.status == "error"
    assert denied_build.diagnostics[0]["code"] == "build_failed"
    assert "path policy" in denied_build.data["build"]["error"]
    assert (adapter_root / "build" / "engine.bin").read_bytes() == b"v1"
