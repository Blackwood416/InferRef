"""Regression tests for the unified CLI error boundary and JSON error contract."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from inferref.cli.main import EXIT_FAIL, EXIT_OK, EXIT_USAGE, main
from inferref.ir.graph import Graph
from inferref.ir.manifest import Manifest
from inferref.ir.operator import OperatorRecord
from inferref.ir.package import TracePackage
from inferref.ir.tensor_value import CaptureInfo, TensorValueRecord
from inferref.ir.values import TensorRef, value_from_dict
from inferref.tensor.codec import write_array


def _make_trace(root: Path) -> Path:
    graph = Graph()
    payload = "tensors/v0.irtensor"
    write_array(root / payload, np.array([1.0, 2.0], dtype=np.float32), dtype="float32")
    graph.values.append(
        TensorValueRecord(
            id=0,
            shape=(2,),
            stride=(1,),
            dtype="float32",
            producer=0,
            capture=CaptureInfo(mode="full", payload=payload),
        )
    )
    graph.operators.append(
        OperatorRecord(
            id=0,
            execution_index=0,
            namespace="aten",
            op="identity",
            overload="default",
            result=TensorRef(0),
        )
    )
    graph.reindex()
    TracePackage(manifest=Manifest(), graph=graph, root=root).save(root)
    return root


def _assert_json_error(
    out: str,
    err: str,
    *,
    expected_code: str | None = None,
    expected_format: str | None = None,
) -> dict[str, Any]:
    assert err == ""
    assert "Traceback" not in out
    payload = json.loads(out)
    assert payload["status"] == "error"
    assert isinstance(payload["error"], dict)
    assert isinstance(payload["error"]["message"], str)
    assert payload["error"]["message"]
    if expected_code is not None:
        assert payload["error"]["code"] == expected_code
    else:
        assert isinstance(payload["error"]["type"], str)
        assert payload["error"]["type"]
    if expected_format is not None:
        assert payload["format"] == expected_format
    return payload


def _assert_text_error(out: str, err: str) -> None:
    assert out == ""
    assert err.startswith("error:")
    assert "Traceback" not in err


# -- 1. Directory passed where a regular file is expected ------------------


def test_directory_input_errors_produce_clean_errors_without_tracebacks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    trace = _make_trace(tmp_path / "trace")
    some_dir = tmp_path / "a_dir"
    some_dir.mkdir()
    adapter = tmp_path / "adapter.json"
    adapter.write_text("{}", encoding="utf-8")

    cases: list[list[str]] = [
        ["contract", "validate", str(some_dir)],
        ["export", str(trace), "-o", str(some_dir)],
        ["suite", "run", str(some_dir), "--adapter", str(adapter), "--runs-dir", str(tmp_path / "runs")],
        ["suite", "report", str(some_dir), "--output", str(tmp_path / "report.html")],
        ["compare", str(trace), str(trace), "--tolerance", str(some_dir)],
        ["agent", "evaluate", str(some_dir), "--report-dir", str(tmp_path / "eval_reports")],
    ]

    for argv in cases:
        rc = main(argv)
        captured = capsys.readouterr()
        assert rc == EXIT_USAGE, f"expected EXIT_USAGE for {argv}"
        _assert_text_error(captured.out, captured.err)

        rc_json = main([*argv, "--json"])
        captured_json = capsys.readouterr()
        assert rc_json == EXIT_USAGE, f"expected EXIT_USAGE for {argv} --json"
        _assert_json_error(captured_json.out, captured_json.err)


@pytest.mark.parametrize("summary_cmd", ["compare", "suite_run"])
def test_directory_input_with_json_summary_emits_json_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], summary_cmd: str
) -> None:
    trace = _make_trace(tmp_path / "trace")
    some_dir = tmp_path / "a_dir"
    some_dir.mkdir()
    adapter = tmp_path / "adapter.json"
    adapter.write_text("{}", encoding="utf-8")

    if summary_cmd == "compare":
        argv = ["compare", str(trace), str(trace), "--tolerance", str(some_dir), "--json-summary"]
    else:
        argv = [
            "suite",
            "run",
            str(some_dir),
            "--adapter",
            str(adapter),
            "--runs-dir",
            str(tmp_path / "runs"),
            "--json-summary",
        ]

    rc = main(argv)
    captured = capsys.readouterr()
    assert rc == EXIT_USAGE
    _assert_json_error(captured.out, captured.err)


# -- 2. Malformed trace graph.json entries ---------------------------------


@pytest.mark.parametrize(
    "bad_graph",
    [
        {"operators": ["not-a-mapping"], "values": [], "inputs": [], "outputs": []},
        {"operators": [{"id": 0, "annotations": ["bad"]}], "values": [], "inputs": [], "outputs": []},
        {"operators": [], "values": [123], "inputs": [], "outputs": []},
        {"operators": [], "values": [], "inputs": ["bad"], "outputs": []},
        ["not-a-mapping-root"],
    ],
)
def test_malformed_graph_json_handled_cleanly_by_inspect(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    bad_graph: Any,
) -> None:
    trace = _make_trace(tmp_path / "bad_trace")
    (trace / "graph.json").write_text(json.dumps(bad_graph), encoding="utf-8")

    rc = main(["inspect", str(trace)])
    captured = capsys.readouterr()
    assert rc == EXIT_USAGE
    _assert_text_error(captured.out, captured.err)

    rc_json = main(["inspect", str(trace), "--json"])
    captured_json = capsys.readouterr()
    assert rc_json == EXIT_USAGE
    payload = _assert_json_error(captured_json.out, captured_json.err)
    assert payload["error"]["type"] == "ValueError"


def test_ir_decoders_raise_value_error_on_non_mapping_inputs() -> None:
    with pytest.raises(ValueError, match="JSON object"):
        OperatorRecord.from_dict("bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="JSON object"):
        OperatorRecord._decode("bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="JSON object"):
        Graph.from_dict(["bad"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="JSON object"):
        value_from_dict("bad")  # type: ignore[arg-type]


# -- 3. Universal --json error envelope across commands --------------------


def test_json_error_envelope_across_cli_commands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    trace = _make_trace(tmp_path / "trace")
    missing = tmp_path / "does_not_exist"

    cases: list[list[str]] = [
        ["inspect", str(missing), "--json"],
        ["analyze", str(missing), "--json"],
        ["validate", str(missing), "--json"],
        ["export", str(missing), "--json"],
        [
            "agent",
            "compare",
            str(missing),
            str(missing),
            "--comparison-config",
            "not-valid-json",
            "--json",
        ],
        [
            "agent",
            "compare",
            str(missing),
            str(missing),
            "--comparison-config",
            "not-valid-json",
            "--json-summary",
        ],
        ["region", "create", str(trace), "--name", "r0", "--json"],
        [
            "region",
            "create",
            str(trace),
            "--name",
            "r0",
            "--from-op",
            "999",
            "--to-op",
            "1000",
            "--json",
        ],
        ["region", "delete", str(trace), "no-such-region", "--json"],
        ["region", "detect", str(trace), "--detector", "no-such-detector", "--json"],
        ["testcase", "extract", str(trace), "-o", str(tmp_path / "tc"), "--json"],
        [
            "testcase",
            "extract",
            str(trace),
            "--region",
            "no-such-region",
            "-o",
            str(tmp_path / "tc2"),
            "--json",
        ],
        ["adapter", "scaffold", str(missing), "-o", str(tmp_path / "adapter_out"), "--json"],
        ["align", "init", str(missing), str(missing), "--json"],
        ["align", "plan", str(missing), "--json"],
        ["align", "run", str(missing), "--json"],
        ["align", "status", str(missing), "--json"],
        ["align", "summary", str(missing), "--json"],
        ["align", "narrow", str(missing), "--json"],
        ["align", "note", str(missing), "op:0", "custom-tool", "note", "--json"],
        ["align", "verify-patch", str(missing), "--json"],
        ["align", "report", str(missing), "--json"],
    ]

    for argv in cases:
        rc = main(argv)
        captured = capsys.readouterr()
        assert rc == EXIT_USAGE, f"expected EXIT_USAGE for {argv}"
        _assert_json_error(captured.out, captured.err)


# -- 4. export --json happy path -------------------------------------------


def test_export_json_happy_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    trace = _make_trace(tmp_path / "trace")

    assert main(["export", str(trace), "--json"]) == EXIT_OK
    captured = capsys.readouterr()
    assert captured.err == ""
    exported = json.loads(captured.out)
    assert "manifest" in exported
    assert "graph" in exported

    out_file = tmp_path / "exported.json"
    assert main(["export", str(trace), "-o", str(out_file), "--json"]) == EXIT_OK
    captured_file = capsys.readouterr()
    assert captured_file.err == ""
    ack = json.loads(captured_file.out)
    assert ack == {"status": "ok", "output": str(out_file)}
    assert json.loads(out_file.read_text(encoding="utf-8"))["graph"]["operators"][0]["id"] == 0


# -- 5. contract show & comparator show stderr routing ---------------------


@pytest.mark.parametrize(
    ("cmd", "unknown_id", "expected_format", "expected_code"),
    [
        ("contract", "missing/contract/v1", "inferref-contract-show", "contract_unknown"),
        ("comparator", "missing/comparator/v1", "inferref-comparator-show", "comparator_unknown"),
    ],
)
def test_show_commands_route_text_errors_to_stderr_and_json_to_stdout(
    capsys: pytest.CaptureFixture[str],
    cmd: str,
    unknown_id: str,
    expected_format: str,
    expected_code: str,
) -> None:
    rc_text = main([cmd, "show", unknown_id])
    captured_text = capsys.readouterr()
    assert rc_text == EXIT_FAIL
    _assert_text_error(captured_text.out, captured_text.err)
    assert unknown_id in captured_text.err

    rc_json = main([cmd, "show", unknown_id, "--json"])
    captured_json = capsys.readouterr()
    assert rc_json == EXIT_FAIL
    _assert_json_error(
        captured_json.out,
        captured_json.err,
        expected_code=expected_code,
        expected_format=expected_format,
    )


# -- 6. suite validate & scenario validate text mode -----------------------


def test_suite_validate_invalid_manifest_shows_error_in_text_mode(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad_suite = tmp_path / "bad_suite.json"
    bad_suite.write_text("{not valid json", encoding="utf-8")

    rc = main(["suite", "validate", str(bad_suite)])
    captured = capsys.readouterr()
    assert rc == EXIT_FAIL
    assert "schema_valid=False" in captured.out
    assert "error:" in captured.out
    assert "None case(s)" not in captured.out
    assert "Suite None:" not in captured.out


def test_scenario_validate_invalid_manifest_shows_issues_without_none_steps(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad_scenario = tmp_path / "bad_scenario"
    bad_scenario.mkdir()
    (bad_scenario / "scenario.json").write_text('{"format": "wrong"}', encoding="utf-8")

    rc = main(["scenario", "validate", str(bad_scenario)])
    captured = capsys.readouterr()
    assert rc == EXIT_FAIL
    assert "schema_valid=False" in captured.out
    assert "error:" in captured.out
    assert "None step(s)" not in captured.out
    assert "Scenario None:" not in captured.out


# -- 7. inspect --tensor <missing> exit code and routing -------------------


def test_inspect_missing_tensor_exits_fail_in_text_and_json_modes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    trace = _make_trace(tmp_path / "trace")

    # Existing tensor still succeeds in both modes.
    assert main(["inspect", str(trace), "--tensor", "0"]) == EXIT_OK
    assert "Tensor t0" in capsys.readouterr().out
    assert main(["inspect", str(trace), "--tensor", "0", "--json"]) == EXIT_OK
    assert json.loads(capsys.readouterr().out)["id"] == 0

    # Missing tensor fails with EXIT_FAIL and clean error routing.
    rc_text = main(["inspect", str(trace), "--tensor", "999"])
    captured_text = capsys.readouterr()
    assert rc_text == EXIT_FAIL
    _assert_text_error(captured_text.out, captured_text.err)
    assert "999" in captured_text.err

    rc_json = main(["inspect", str(trace), "--tensor", "999", "--json"])
    captured_json = capsys.readouterr()
    assert rc_json == EXIT_FAIL
    payload = _assert_json_error(captured_json.out, captured_json.err)
    assert "999" in payload["error"]["message"]


# -- 8. Guardrails: BrokenPipeError & internal bugs ------------------------


def test_main_preserves_broken_pipe_exit_ok_and_does_not_swallow_internal_bugs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _raise_broken_pipe(_args: Any) -> int:
        raise BrokenPipeError("broken pipe")

    def _raise_runtime_error(_args: Any) -> int:
        raise RuntimeError("unexpected internal bug")

    import importlib

    cli_main = importlib.import_module("inferref.cli.main")

    monkeypatch.setattr(cli_main, "cmd_doctor", _raise_broken_pipe)
    assert main(["doctor"]) == EXIT_OK

    monkeypatch.setattr(cli_main, "cmd_doctor", _raise_runtime_error)
    with pytest.raises(RuntimeError, match="unexpected internal bug"):
        main(["doctor"])
