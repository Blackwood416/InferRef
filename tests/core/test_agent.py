"""Framework-neutral Agent protocol and engine-adapter tests."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from inferref.agent import (
    capabilities,
    compare_outputs,
    context,
    run_engine,
    run_scenario,
)
from inferref.agent.adapter import _scan_artifacts
from inferref.agent.protocol import ENGINE_ADAPTER_FORMAT, ENGINE_ADAPTER_VERSION
from inferref.cli.main import EXIT_OK, main
from inferref.ir.version import INFERREF_VERSION
from inferref.tensor import codec

REPO_ROOT = Path(__file__).resolve().parents[2]
SCENARIO_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "scenarios" / "kv-chain"
COPY_ENGINE = REPO_ROOT / "tests" / "fixtures" / "adapters" / "copy_engine.py"

ENGINE_SOURCE = r"""from __future__ import annotations
import json
import os
import sys
from pathlib import Path
import numpy as np
from inferref.tensor import codec

testcase = Path(sys.argv[1])
output = Path(sys.argv[2])
output.mkdir(parents=True, exist_ok=True)
manifest = json.loads((testcase / "testcase.json").read_text(encoding="utf-8"))
entry = manifest["inputs"][0]
value = codec.read(testcase / entry["payload"]).as_comparable()
if os.environ.get("INFERREF_ENGINE_MODE") == "error":
    print("deliberate adapter failure", file=sys.stderr)
    raise SystemExit(17)
result = value + (2.0 if os.environ.get("INFERREF_ENGINE_MODE") == "mismatch" else 1.0)
codec.write_array(output / "out.irtensor", np.asarray(result, dtype=np.float32))
"""


def _make_testcase(root: Path) -> Path:
    values = np.arange(6, dtype=np.float32).reshape(2, 3)
    input_path = codec.write_array(root / "inputs" / "x.irtensor", values)
    output_path = codec.write_array(
        root / "reference" / "out.irtensor", values + 1.0
    )
    input_metadata = codec.read(input_path).to_metadata()
    output_metadata = codec.read(output_path).to_metadata()
    manifest = {
        "format": "inferref-testcase",
        "format_version": "0.1",
        "name": "agent-add-one",
        "reproducible": True,
        "origin": {"kind": "test"},
        "inputs": [
            {
                "name": "x",
                "value_id": 1,
                "payload": "inputs/x.irtensor",
                **input_metadata,
            }
        ],
        "outputs": [
            {
                "name": "out",
                "value_id": 2,
                "payload": "reference/out.irtensor",
                **output_metadata,
            }
        ],
        "nodes": [],
        "values": [
            {"id": 1, **input_metadata},
            {"id": 2, **output_metadata},
        ],
    }
    (root / "testcase.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def _make_adapter(
    root: Path,
    script: Path,
    *,
    mode: str | None = None,
    command: list[str] | None = None,
    timeout_seconds: float = 30,
    max_output_chars: int = 65_536,
    max_artifact_bytes: int = 1_073_741_824,
    max_artifact_files: int = 10_000,
) -> Path:
    payload = {
        "format": ENGINE_ADAPTER_FORMAT,
        "format_version": ENGINE_ADAPTER_VERSION,
        "name": "test-engine",
        "command": command or ["{python}", str(script), "{testcase}", "{output}"],
        "timeout_seconds": timeout_seconds,
        "max_output_chars": max_output_chars,
        "max_artifact_bytes": max_artifact_bytes,
        "max_artifact_files": max_artifact_files,
        "target_device": "cpu",
        "capabilities": {
            "device_types": ["cpu"],
            "dtypes": ["float32", "float16", "bfloat16", "int64"],
            "max_rank": 8,
            "features": [
                "multiple_outputs",
                "strided_inputs",
                "alias_effects",
                "mutation_effects",
            ],
        },
    }
    if mode is not None:
        payload["environment"] = {"INFERREF_ENGINE_MODE": mode}
    path = root / "adapter.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _fixture(tmp_path: Path, *, mode: str | None = None) -> tuple[Path, Path]:
    testcase = _make_testcase(tmp_path / "testcase")
    script = tmp_path / "engine.py"
    script.write_text(ENGINE_SOURCE, encoding="utf-8")
    return testcase, _make_adapter(tmp_path, script, mode=mode)


def _scenario_adapter(
    tmp_path: Path, *, corruption: str | None = None
) -> Path:
    payload = {
        "format": ENGINE_ADAPTER_FORMAT,
        "format_version": ENGINE_ADAPTER_VERSION,
        "name": "kv-copy",
        "target_device": "cpu",
        "capabilities": {
            "device_types": ["cpu"],
            "dtypes": ["float32"],
            "max_rank": 8,
            "features": ["multiple_outputs"],
        },
        "command": ["{python}", str(COPY_ENGINE), "{testcase}", "{output}"],
    }
    if corruption is not None:
        payload["environment"] = {"INFERREF_ENGINE_STATE_CORRUPTION": corruption}
    path = tmp_path / "scenario-adapter.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_capabilities_are_versioned_and_actionable() -> None:
    payload = capabilities().to_dict()
    assert payload["protocol"] == {
        "format": "inferref-agent-response",
        "version": "0.1",
    }
    assert payload["data"]["inferref_version"] == INFERREF_VERSION
    assert "inferref_run_engine" in payload["data"]["mcp_tools"]
    assert payload["next_actions"][0]["operation"] == "context"


def test_capabilities_advertise_run_scenario() -> None:
    payload = capabilities().to_dict()
    operations = [item["name"] for item in payload["data"]["operations"]]
    assert "run_scenario" in operations
    assert "inferref_run_scenario" in payload["data"]["mcp_tools"]


def test_testcase_context_is_compact_and_actionable(tmp_path: Path) -> None:
    testcase = _make_testcase(tmp_path / "testcase")
    response = context(testcase)
    assert response.status == "ok"
    assert response.data["artifact"] == "testcase"
    assert response.data["reproducible"] is True
    assert response.next_actions[0]["operation"] == "run_engine"


def test_engine_adapter_passes_and_never_reuses_output_directory(
    tmp_path: Path,
) -> None:
    testcase, adapter = _fixture(tmp_path)
    first = run_engine(testcase, adapter, tmp_path / "runs")
    second = run_engine(testcase, adapter, tmp_path / "runs")

    assert first.status == second.status == "pass"
    assert first.data["output"] != second.data["output"]
    assert first.data["execution"]["command"][0] == str(Path(sys.executable).absolute())
    assert Path(first.data["output"], "inferref-run.json").is_file()
    assert first.data["comparison"]["status"] == "pass"


def test_engine_mismatch_is_distinct_from_execution_error(tmp_path: Path) -> None:
    testcase, adapter = _fixture(tmp_path, mode="mismatch")
    response = run_engine(testcase, adapter, tmp_path / "runs")

    assert response.status == "fail"
    assert response.data["status"] == "mismatch"
    assert response.data["comparison"]["first_failure"]["name"] == "out"
    assert response.data["adapter"]["environment_keys"] == ["INFERREF_ENGINE_MODE"]
    assert "environment" not in response.data["adapter"]
    assert response.next_actions[0]["operation"] == "modify_engine"


def test_engine_process_error_is_structured_and_persisted(tmp_path: Path) -> None:
    testcase, adapter = _fixture(tmp_path, mode="error")
    response = run_engine(testcase, adapter, tmp_path / "runs")

    assert response.status == "error"
    assert response.data["status"] == "execution_error"
    assert response.data["execution"]["exit_code"] == 17
    assert "deliberate adapter failure" in response.data["execution"]["stderr"]
    assert Path(response.data["output"], "inferref-run.json").is_file()


def test_agent_run_scenario_envelope_pass_and_fail(tmp_path: Path) -> None:
    adapter = _scenario_adapter(tmp_path)
    response = run_scenario(
        SCENARIO_FIXTURE,
        adapter,
        tmp_path / "runs",
        state_mode="engine",
        compare_state=True,
    )
    assert response.operation == "run_scenario"
    assert response.status == "pass"
    assert response.data["format"] == "inferref-scenario-run"
    assert response.data["status"] == "pass"
    assert response.next_actions == ()

    corrupt = _scenario_adapter(tmp_path, corruption="value")
    failing = run_scenario(
        SCENARIO_FIXTURE,
        corrupt,
        tmp_path / "failing-runs",
        state_mode="engine",
        compare_state=True,
    )
    assert failing.status == "fail"
    assert failing.data["status"] == "fail"
    assert failing.next_actions[0]["step"] == "prefill"
    assert failing.diagnostics[0]["code"] == "state_mismatch"


def test_agent_run_scenario_error_maps_to_envelope_error(tmp_path: Path) -> None:
    adapter = _scenario_adapter(tmp_path)
    data = json.loads(adapter.read_text(encoding="utf-8"))
    data["cwd"] = "missing-directory"
    adapter.write_text(json.dumps(data), encoding="utf-8")
    response = run_scenario(SCENARIO_FIXTURE, adapter, tmp_path / "runs")
    assert response.status == "error"
    assert response.data["status"] == "error"
    assert response.diagnostics[0]["severity"] == "error"


def test_stdout_flood_hits_hard_limit_without_unbounded_capture(tmp_path: Path) -> None:
    testcase = _make_testcase(tmp_path / "testcase")
    script = tmp_path / "flood.py"
    script.write_text(
        "import os\nwhile True:\n    os.write(1, b'x' * 65536)\n",
        encoding="utf-8",
    )
    adapter = _make_adapter(
        tmp_path,
        script,
        command=["{python}", str(script), "{testcase}", "{output}"],
        max_output_chars=4096,
    )

    response = run_engine(testcase, adapter, tmp_path / "runs")

    assert response.status == "error"
    assert response.data["status"] == "output_limit"
    execution = response.data["execution"]
    assert execution["stdout_bytes"] > 4096
    assert len(execution["stdout"].encode()) < 4300
    assert (
        Path(response.data["output"], execution["stdout_path"]).stat().st_size
        == 4096
    )


def _wait_for_process_exit(pid: int, timeout: float = 2.5) -> bool:
    """Return True as soon as *pid* has exited, or False if still alive at *timeout*."""

    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        synchronize = 0x00100000
        wait_object_0 = 0x00000000
        error_invalid_parameter = 87

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.WaitForSingleObject.restype = wintypes.DWORD
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        handle = kernel32.OpenProcess(synchronize, False, pid)
        if not handle:
            err = ctypes.get_last_error()
            if err == error_invalid_parameter:
                return True
            raise ctypes.WinError(err)
        try:
            result = kernel32.WaitForSingleObject(handle, int(timeout * 1000))
            return bool(result == wait_object_0)
        finally:
            kernel32.CloseHandle(handle)

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            pass
        time.sleep(0.01)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False


def test_timeout_terminates_descendant_process(tmp_path: Path) -> None:
    testcase = _make_testcase(tmp_path / "testcase")
    pid_file = tmp_path / "descendant.pid"
    marker = tmp_path / "descendant-survived"
    script = tmp_path / "spawn_child.py"
    script.write_text(
        """import pathlib, subprocess, sys, time
pid_file = pathlib.Path(sys.argv[3])
marker = sys.argv[4]
code = (
    "import os, pathlib, sys, time; "
    "pid_path = pathlib.Path(sys.argv[1]); "
    "tmp = pid_path.with_suffix('.tmp'); "
    "tmp.write_text(str(os.getpid()), encoding='utf-8'); "
    "os.replace(tmp, pid_path); "
    "time.sleep(60); "
    "pathlib.Path(sys.argv[2]).write_text('alive', encoding='utf-8')"
)
subprocess.Popen(
    [sys.executable, "-S", "-c", code, str(pid_file), marker],
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
while not pid_file.exists():
    time.sleep(0.01)
time.sleep(60)
""",
        encoding="utf-8",
    )
    adapter = _make_adapter(
        tmp_path,
        script,
        command=[
            "{python}",
            "-S",
            str(script),
            "{testcase}",
            "{output}",
            str(pid_file),
            str(marker),
        ],
        timeout_seconds=2.0,
    )

    response = run_engine(testcase, adapter, tmp_path / "runs")

    assert response.status == "error"
    assert response.data["status"] == "timeout"
    assert pid_file.is_file(), "descendant process did not start before timeout"
    descendant_pid = int(pid_file.read_text(encoding="utf-8").strip())
    assert _wait_for_process_exit(descendant_pid), "descendant process survived timeout"
    assert not marker.exists()


def test_normal_exit_also_cleans_up_descendants(tmp_path: Path) -> None:
    testcase = _make_testcase(tmp_path / "testcase")
    pid_file = tmp_path / "detached-descendant.pid"
    marker = tmp_path / "detached-descendant-survived"
    script = tmp_path / "exit_with_child.py"
    script.write_text(
        """import json, pathlib, subprocess, sys, time
import numpy as np
from inferref.tensor import codec
pid_file = pathlib.Path(sys.argv[3])
marker = sys.argv[4]
code = (
    "import os, pathlib, sys, time; "
    "pid_path = pathlib.Path(sys.argv[1]); "
    "tmp = pid_path.with_suffix('.tmp'); "
    "tmp.write_text(str(os.getpid()), encoding='utf-8'); "
    "os.replace(tmp, pid_path); "
    "time.sleep(60); "
    "pathlib.Path(sys.argv[2]).write_text('alive', encoding='utf-8')"
)
subprocess.Popen(
    [sys.executable, "-c", code, str(pid_file), marker],
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
while not pid_file.exists():
    time.sleep(0.01)
testcase = pathlib.Path(sys.argv[1])
output = pathlib.Path(sys.argv[2])
manifest = json.loads((testcase / "testcase.json").read_text())
value = codec.read(testcase / manifest["inputs"][0]["payload"]).as_comparable()
codec.write_array(output / "out.irtensor", np.asarray(value + 1, dtype=np.float32))
""",
        encoding="utf-8",
    )
    adapter = _make_adapter(
        tmp_path,
        script,
        command=[
            "{python}",
            str(script),
            "{testcase}",
            "{output}",
            str(pid_file),
            str(marker),
        ],
    )

    response = run_engine(testcase, adapter, tmp_path / "runs")

    assert response.status == "pass"
    assert pid_file.is_file(), "descendant process did not start before exit"
    descendant_pid = int(pid_file.read_text(encoding="utf-8").strip())
    assert _wait_for_process_exit(descendant_pid), "descendant process survived exit"
    assert not marker.exists()
    expected_strategy = (
        "windows_job_object" if sys.platform == "win32" else "posix_process_group"
    )
    assert response.data["execution"]["process_tree_strategy"] == expected_strategy


def test_artifact_growth_is_detected_during_execution(tmp_path: Path) -> None:
    testcase = _make_testcase(tmp_path / "testcase")
    script = tmp_path / "large_artifact.py"
    script.write_text(
        """import pathlib, sys, time
output = pathlib.Path(sys.argv[2])
with (output / "huge.bin").open("wb") as stream:
    while True:
        stream.write(b'x' * 65536)
        stream.flush()
        time.sleep(0.005)
""",
        encoding="utf-8",
    )
    adapter = _make_adapter(
        tmp_path,
        script,
        command=["{python}", str(script), "{testcase}", "{output}"],
        max_artifact_bytes=131_072,
    )

    response = run_engine(testcase, adapter, tmp_path / "runs")

    assert response.status == "error"
    assert response.data["status"] == "artifact_limit"
    assert response.data["execution"]["artifact_bytes"] > 131_072


def test_many_small_artifacts_hit_file_limit(tmp_path: Path) -> None:
    testcase = _make_testcase(tmp_path / "testcase")
    script = tmp_path / "many_artifacts.py"
    script.write_text(
        """import pathlib, sys
output = pathlib.Path(sys.argv[2])
index = 0
while True:
    (output / f"artifact-{index}.tmp").touch()
    index += 1
""",
        encoding="utf-8",
    )
    adapter = _make_adapter(
        tmp_path,
        script,
        command=["{python}", str(script), "{testcase}", "{output}"],
        max_artifact_files=64,
    )

    response = run_engine(testcase, adapter, tmp_path / "runs")

    assert response.status == "error"
    assert response.data["status"] == "artifact_file_limit"
    execution = response.data["execution"]
    assert execution["artifact_files"] > 64
    assert execution["artifact_scan_entries"] >= execution["artifact_files"]


def test_artifact_scan_honors_an_expired_deadline(tmp_path: Path) -> None:
    scan = _scan_artifacts(
        tmp_path,
        deadline=time.monotonic() - 1.0,
        max_bytes=1_024,
        max_files=16,
    )

    assert scan.limit == "deadline"
    assert scan.entries == 0


def test_artifact_scan_bounds_directory_only_trees(tmp_path: Path) -> None:
    for index in range(1_025):
        (tmp_path / f"directory-{index}").mkdir()

    scan = _scan_artifacts(
        tmp_path,
        deadline=time.monotonic() + 30.0,
        max_bytes=1_024,
        max_files=16,
    )

    assert scan.limit == "entries"
    assert scan.files == 0
    assert scan.entries == 1_025


def test_invalid_adapter_command_is_rejected_without_running(tmp_path: Path) -> None:
    testcase, _ = _fixture(tmp_path)
    adapter = _make_adapter(
        tmp_path,
        tmp_path / "engine.py",
        command=["{python}", "engine.py"],
    )
    response = run_engine(testcase, adapter, tmp_path / "runs")
    assert response.status == "error"
    assert response.diagnostics[0]["code"] == "adapter_failed"
    assert "testcase" in response.diagnostics[0]["message"]
    assert not (tmp_path / "runs").exists()


def test_malformed_adapter_types_return_protocol_error(tmp_path: Path) -> None:
    testcase = _make_testcase(tmp_path / "testcase")
    adapter = tmp_path / "adapter.json"
    adapter.write_text("[]", encoding="utf-8")
    response = run_engine(testcase, adapter, tmp_path / "runs")
    assert response.status == "error"
    assert "JSON object" in response.diagnostics[0]["message"]


def test_context_rejects_unknown_testcase_version(tmp_path: Path) -> None:
    testcase = _make_testcase(tmp_path / "testcase")
    manifest_path = testcase / "testcase.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["format_version"] = "9.0"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    response = context(testcase)
    assert response.status == "error"
    assert "unsupported testcase format_version" in response.diagnostics[0]["message"]


def test_compare_outputs_returns_agent_envelope(tmp_path: Path) -> None:
    testcase = _make_testcase(tmp_path / "testcase")
    codec.write_array(
        tmp_path / "engine" / "out.irtensor",
        np.arange(6, dtype=np.float32).reshape(2, 3) + 1.0,
    )
    response = compare_outputs(testcase, tmp_path / "engine")
    assert response.status == "pass"
    assert response.data["status"] == "pass"


def test_agent_cli_emits_same_json_contract(tmp_path: Path, capsys) -> None:
    testcase = _make_testcase(tmp_path / "testcase")
    assert main(["agent", "context", str(testcase), "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["operation"] == "context"
    assert payload["data"]["artifact"] == "testcase"


def _spawn_for_wait_with_limits(
    tmp_path: Path,
    code: str,
    *,
    max_output_bytes: int = 16_384,
) -> tuple[object, Path, tuple[object, object]]:
    import subprocess
    from inferref.agent import process_policy

    output_dir = tmp_path / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    stdout = process_policy.StreamCapture(tmp_path / "stdout.log", max_output_bytes)
    stderr = process_policy.StreamCapture(tmp_path / "stderr.log", max_output_bytes)
    options: dict[str, object] = (
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        if os.name == "nt"
        else {"start_new_session": True}
    )
    process = subprocess.Popen(
        [sys.executable, "-c", code, str(output_dir)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        shell=False,
        **options,
    )
    stdout.start(process.stdout)
    stderr.start(process.stderr)
    return process, output_dir, (stdout, stderr)


def test_wait_with_limits_defers_initial_scan_and_avoids_sleep_polling(
    tmp_path: Path, monkeypatch
) -> None:
    import subprocess
    from inferref.agent import process_policy

    output_dir = tmp_path / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    captures = (
        process_policy.StreamCapture(tmp_path / "stdout.log", 1024),
        process_policy.StreamCapture(tmp_path / "stderr.log", 1024),
    )

    clock = 100.0
    scan_calls = 0
    sleep_calls: list[float] = []
    wait_timeouts: list[float | None] = []
    original_scan = process_policy.scan_artifacts

    def fake_monotonic() -> float:
        return clock

    def counting_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)

    def counting_scan(*args, **kwargs):
        nonlocal scan_calls
        scan_calls += 1
        return original_scan(*args, **kwargs)

    class _FakeProcess:
        pid = 999999

        def __init__(self) -> None:
            self.returncode: int | None = None
            self._wait_calls = 0

        def poll(self) -> int | None:
            return self.returncode

        def wait(self, timeout: float | None = None) -> int:
            nonlocal clock
            wait_timeouts.append(timeout)
            self._wait_calls += 1
            if timeout is not None and self._wait_calls == 1:
                # First bounded wait expires before _ARTIFACT_SCAN_SECONDS;
                # loop must wake and retry without sleeping or scanning early.
                clock += timeout
                raise subprocess.TimeoutExpired(cmd=["fake"], timeout=timeout)
            self.returncode = 0
            return 0

    monkeypatch.setattr(process_policy.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(process_policy.time, "sleep", counting_sleep)
    monkeypatch.setattr(process_policy, "scan_artifacts", counting_scan)
    monkeypatch.setattr(process_policy, "_RESOURCE_POLL_SECONDS", 0.05)
    monkeypatch.setattr(process_policy, "_ARTIFACT_SCAN_SECONDS", 0.25)
    if os.name != "nt":
        monkeypatch.setattr(process_policy.os, "killpg", lambda _pid, _sig: None)

    process = _FakeProcess()
    status, scan = process_policy.wait_with_limits(
        process,  # type: ignore[arg-type]
        deadline=clock + 5.0,
        output_path=output_dir,
        max_artifact_bytes=1024 * 1024,
        max_artifact_files=64,
        captures=captures,
        windows_job=None,
    )

    assert status == "completed"
    assert scan.limit is None
    assert scan_calls == 1
    assert sleep_calls == []
    bounded_waits = [t for t in wait_timeouts if t is not None]
    assert len(bounded_waits) == 2
    assert all(0.0 < t <= process_policy._RESOURCE_POLL_SECONDS for t in bounded_waits)
    assert wait_timeouts[-1] is None


def test_wait_with_limits_enforces_timeout_output_and_artifact_limits(
    tmp_path: Path,
) -> None:
    from inferref.agent import process_policy

    # 1. Expired deadline at entry triggers timeout immediately.
    proc_expired, out_expired, cap_expired = _spawn_for_wait_with_limits(
        tmp_path / "expired",
        "import time; time.sleep(10)",
    )
    status, _ = process_policy.wait_with_limits(
        proc_expired,
        deadline=time.monotonic() - 1.0,
        output_path=out_expired,
        max_artifact_bytes=1024 * 1024,
        max_artifact_files=64,
        captures=cap_expired,
        windows_job=None,
    )
    for capture in cap_expired:
        capture.join()
    assert status == "timeout"

    # 2. Running child exceeding deadline triggers timeout.
    proc_timeout, out_timeout, cap_timeout = _spawn_for_wait_with_limits(
        tmp_path / "timeout",
        "import time; time.sleep(10)",
    )
    status, _ = process_policy.wait_with_limits(
        proc_timeout,
        deadline=time.monotonic() + 0.05,
        output_path=out_timeout,
        max_artifact_bytes=1024 * 1024,
        max_artifact_files=64,
        captures=cap_timeout,
        windows_job=None,
    )
    for capture in cap_timeout:
        capture.join()
    assert status == "timeout"

    # 3. Stdout flood triggers output_limit.
    proc_output, out_output, cap_output = _spawn_for_wait_with_limits(
        tmp_path / "output_limit",
        "import os\nwhile True:\n    os.write(1, b'x' * 4096)\n",
        max_output_bytes=1024,
    )
    status, _ = process_policy.wait_with_limits(
        proc_output,
        deadline=time.monotonic() + 5.0,
        output_path=out_output,
        max_artifact_bytes=1024 * 1024,
        max_artifact_files=64,
        captures=cap_output,
        windows_job=None,
    )
    for capture in cap_output:
        capture.join()
    assert status == "output_limit"

    # 4. Short-lived child exceeding artifact byte limit is caught post-exit.
    proc_bytes, out_bytes, cap_bytes = _spawn_for_wait_with_limits(
        tmp_path / "artifact_bytes",
        "import pathlib, sys; (pathlib.Path(sys.argv[1]) / 'big.bin').write_bytes(b'x' * 512)",
    )
    status, scan = process_policy.wait_with_limits(
        proc_bytes,
        deadline=time.monotonic() + 5.0,
        output_path=out_bytes,
        max_artifact_bytes=128,
        max_artifact_files=64,
        captures=cap_bytes,
        windows_job=None,
    )
    for capture in cap_bytes:
        capture.join()
    assert status == "artifact_limit"
    assert scan.total_bytes > 128

    # 5. Short-lived child exceeding artifact file limit is caught post-exit.
    proc_files, out_files, cap_files = _spawn_for_wait_with_limits(
        tmp_path / "artifact_files",
        "import pathlib, sys\nroot = pathlib.Path(sys.argv[1])\nfor i in range(8):\n    (root / f'f{i}.tmp').touch()\n",
    )
    status, scan = process_policy.wait_with_limits(
        proc_files,
        deadline=time.monotonic() + 5.0,
        output_path=out_files,
        max_artifact_bytes=1024 * 1024,
        max_artifact_files=4,
        captures=cap_files,
        windows_job=None,
    )
    for capture in cap_files:
        capture.join()
    assert status == "artifact_file_limit"
    assert scan.files > 4
