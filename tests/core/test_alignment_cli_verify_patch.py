"""CLI coverage for ``inferref align verify-patch`` (0.13.2 parity)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from inferref.cli.main import main
from inferref.ir.graph import Graph
from inferref.ir.manifest import Manifest
from inferref.ir.module import ModuleRecord
from inferref.ir.operator import OperatorRecord
from inferref.ir.package import TracePackage
from inferref.ir.region import RegionRecord
from inferref.ir.tensor_value import CaptureInfo, TensorValueRecord
from inferref.ir.values import TensorRef
from inferref.tensor.codec import write_array

ENGINE_SOURCE = """\
import shutil
import struct
import sys
from pathlib import Path

adapter_dir = Path(__file__).resolve().parent
binary = adapter_dir / "build" / "engine.bin"
mode = binary.read_bytes() if binary.is_file() else b""
testcase, output = Path(sys.argv[1]), Path(sys.argv[2])
output.mkdir(parents=True, exist_ok=True)
shutil.copytree(testcase / "reference", output, dirs_exist_ok=True)
if mode == b"v1":
    for tensor in sorted(output.glob("*.irtensor")):
        data = bytearray(tensor.read_bytes())
        header_size = int.from_bytes(data[6:8], "little")
        value = struct.unpack_from("<f", data, header_size)[0]
        struct.pack_into("<f", data, header_size, value + 1.0)
        tensor.write_bytes(data)
"""


def _make_trace(root: Path) -> None:
    payloads = root / "payloads"
    payloads.mkdir(parents=True, exist_ok=True)
    for index, values in enumerate(
        ([1.0, 2.0], [2.0, 4.0], [4.0, 8.0], [8.0, 16.0]), start=1
    ):
        write_array(
            payloads / f"v{index}.irtensor",
            np.array(values, dtype=np.float32),
        )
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
    package = TracePackage(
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
    package.save(root)


def _make_adapter(root: Path, *, build_argv: list[str] | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "build").mkdir(parents=True, exist_ok=True)
    (root / "build" / "engine.bin").write_bytes(b"v1")
    engine = root / "engine.py"
    engine.write_text(ENGINE_SOURCE, encoding="utf-8")
    document = {
        "format": "inferref-engine-adapter",
        "format_version": "0.3",
        "name": "verify-patch-cli",
        "target_device": "cpu",
        "capabilities": {
            "device_types": ["cpu"],
            "dtypes": ["float32"],
            "max_rank": 4,
            "features": [],
        },
        "command": ["{python}", str(engine), "{testcase}", "{output}"],
        "binary_paths": ["build/engine.bin"],
        "build": {
            "argv": build_argv
            or [
                "{python}",
                "-c",
                "from pathlib import Path; Path('engine.bin').write_bytes(b'v2')",
            ],
            "cwd": "build",
        },
    }
    adapter = root / "adapter.json"
    adapter.write_text(json.dumps(document, indent=2), encoding="utf-8")
    return adapter


def _failing_session(tmp_path: Path, *, build_argv: list[str] | None = None) -> tuple[Path, Path]:
    trace = tmp_path / "trace"
    _make_trace(trace)
    adapter = _make_adapter(tmp_path / "adapter-root", build_argv=build_argv)
    session = tmp_path / "session"
    assert (
        main(
            [
                "align",
                "init",
                str(trace),
                str(adapter),
                "--dir",
                str(session),
                "--json",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "align",
                "run",
                str(session),
                "--limit",
                "1",
                "--boundary",
                "region:2",
                "--json",
            ]
        )
        == 1
    )
    return session, adapter


def test_verify_patch_cli_json_unchanged_and_no_neighbors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session, _ = _failing_session(tmp_path)
    capsys.readouterr()
    ret = main(
        [
            "align",
            "verify-patch",
            str(session),
            "--no-neighbors",
            "--json",
        ]
    )
    assert ret == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["protocol"]["format"] == "inferref-agent-response"
    assert payload["operation"] == "verify_patch"
    assert payload["status"] == "fail"
    assert payload["data"]["binary_changed"] is False
    assert "unchanged" in payload["data"]["warning"]
    assert payload["data"]["neighbor_results"] == []
    assert payload["data"]["current_status"] == "fail"


def test_verify_patch_cli_rebuild_passes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session, _ = _failing_session(tmp_path)
    capsys.readouterr()
    ret = main(
        [
            "align",
            "verify-patch",
            str(session),
            "--rebuild",
            "--no-neighbors",
            "--json",
        ]
    )
    assert ret == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "pass"
    assert payload["data"]["binary_changed"] is True
    assert payload["data"]["warning"] is None
    assert payload["data"]["current_status"] == "pass"
    assert payload["data"]["build"]["status"] == "ok"


def test_verify_patch_cli_build_failure_is_nonzero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session, _ = _failing_session(
        tmp_path,
        build_argv=[
            "{python}",
            "-c",
            "import sys; print('build broke', file=sys.stderr); sys.exit(7)",
        ],
    )
    capsys.readouterr()
    ret = main(["align", "verify-patch", str(session), "--rebuild", "--json"])
    assert ret == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "error"
    assert payload["diagnostics"]
    assert payload["diagnostics"][0]["code"] == "build_failed"


def test_verify_patch_cli_adapter_digest_mismatch_is_nonzero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session, adapter = _failing_session(tmp_path)
    document = json.loads(adapter.read_text(encoding="utf-8"))
    document["name"] = "tampered-adapter"
    adapter.write_text(json.dumps(document, indent=2), encoding="utf-8")
    capsys.readouterr()
    ret = main(["align", "verify-patch", str(session), "--json"])
    assert ret == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "error"
    assert payload["diagnostics"][0]["code"] == "adapter_digest_mismatch"


def test_verify_patch_cli_missing_session_is_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ret = main(["align", "verify-patch", str(tmp_path / "missing"), "--json"])
    assert ret == 2
    captured = capsys.readouterr()
    assert captured.err == ""
    payload = json.loads(captured.out)
    assert payload["status"] == "error"
    assert "no alignment session found" in payload["error"]["message"]
