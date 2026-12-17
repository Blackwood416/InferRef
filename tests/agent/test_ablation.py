"""Evaluation v0.3 ablation arms, repeats, checker and attestation 0.6 tests."""

from __future__ import annotations

import hashlib
import json
import os
import random
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from inferref.agent import evaluation_host
from inferref.agent.ablation.arms import (
    ARMS,
    arm_diagnostic_mode,
    no_inferref_prompt,
    resolve_arms,
    validate_repeat_options,
)
from inferref.agent.ablation.checker import (
    CHECKER_TOOL,
    load_checker_audit,
    render_checker_script,
)
from inferref.agent.ablation.ordering import (
    build_trial_order,
    randomization_seed,
)
from inferref.agent.ablation.statistics import aggregate_trials, percentile_stats
from inferref.agent.evaluation import (
    ATTESTATION_FORMAT,
    ATTESTATION_READ_VERSIONS,
    ATTESTATION_VERSION,
    CANDIDATE_URI,
    EVALUATION_READ_VERSIONS,
    EVALUATION_REPORT_FORMAT,
    EVALUATION_REPORT_READ_VERSIONS,
    EVALUATION_VERSION,
    RUNS_URI,
    VISIBLE_URI,
    EvaluationBenchmark,
    EvaluationSession,
    _canonical_json_sha256,
    load_evaluation_report,
    prepare_workspace,
    verify_attestation_digest,
)
from inferref.agent.evaluation_host import (
    AgentProcessResult,
    _agent_command,
    _runner_evidence_valid,
    build_public_attestation,
    evaluate_benchmark,
    run_agent_cli,
)
from inferref.agent.protocol import AgentProtocolError

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_PATH = REPO_ROOT / "examples" / "agent_eval" / "rope_sign" / "benchmark.json"
WRONG = "return np.concatenate((second, -first), axis=-1)"
FIXED = "return np.concatenate((-second, first), axis=-1)"
ARMS_ALL = ("inferref_full", "inferref_status_only", "no_inferref")


def _benchmark() -> EvaluationBenchmark:
    return EvaluationBenchmark.load(BENCHMARK_PATH)


def _benchmark_copy(tmp_path: Path, **success_changes: object) -> Path:
    directory = tmp_path / "benchmark"
    directory.mkdir()
    manifest = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    manifest["success"].update(success_changes)
    (directory / "benchmark.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    for name in ("engine.py", "TASK.md"):
        (directory / name).write_bytes((BENCHMARK_PATH.parent / name).read_bytes())
    return directory / "benchmark.json"


def _process(
    root: Path,
    *,
    duration_ms: float = 1.0,
    usage: dict[str, object] | None = None,
    runner_evidence: dict[str, object] | None = None,
    model_evidence: dict[str, object] | None = None,
) -> AgentProcessResult:
    stdout = root / "stdout.jsonl"
    stderr = root / "stderr.log"
    stdout.parent.mkdir(parents=True, exist_ok=True)
    stdout.write_text("", encoding="utf-8")
    stderr.write_text("", encoding="utf-8")
    return AgentProcessResult(
        command=("fake-agent",),
        exit_code=0,
        timed_out=False,
        duration_ms=duration_ms,
        stdout_path=stdout,
        stderr_path=stderr,
        stdout="",
        stderr="",
        usage=usage or {},
        runner_evidence=runner_evidence or {},
        model_evidence=model_evidence or {},
    )


def _all_arm_driver(
    agent: str,
    model: str,
    benchmark: EvaluationBenchmark,
    workspace: Path,
    session_root: Path,
    audit_path: Path,
    **kwargs: object,
) -> AgentProcessResult:
    arm = str(kwargs.get("arm", "inferref_full"))
    trial_index = int(kwargs.get("trial_index", 0))
    diagnostic_mode = kwargs.get("diagnostic_mode")
    if arm == "no_inferref":
        trial_root = workspace.parent
        checker = trial_root / "check.py"

        def run_checker() -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [
                    sys.executable,
                    str(checker),
                    "--engine",
                    str(workspace / "engine.py"),
                ],
                cwd=workspace,
                capture_output=True,
                text=True,
                check=False,
            )

        first = run_checker()
        assert first.stdout.strip() == "FAIL"
        source = (workspace / "engine.py").read_text(encoding="utf-8")
        (workspace / "engine.py").write_text(
            source.replace(WRONG, FIXED), encoding="utf-8"
        )
        for _ in range(trial_index + 1):
            outcome = run_checker()
            assert outcome.stdout.strip() == "PASS"
        return _process(
            trial_root,
            duration_ms=1000.0 * (trial_index + 1),
            usage=None,
        )
    session = EvaluationSession(
        benchmark,
        workspace,
        session_root,
        audit_path,
        diagnostic_mode=str(diagnostic_mode or "full"),
    )
    session.audit("inferref_capabilities", session.capabilities())
    session.audit("inferref_context", session.context(VISIBLE_URI))
    first = session.run_visible(VISIBLE_URI, CANDIDATE_URI, RUNS_URI)
    session.audit("inferref_run_engine", first)
    source = (workspace / "engine.py").read_text(encoding="utf-8")
    (workspace / "engine.py").write_text(
        source.replace(WRONG, FIXED), encoding="utf-8"
    )
    for _ in range(trial_index + 1):
        outcome = session.run_visible(VISIBLE_URI, CANDIDATE_URI, RUNS_URI)
        session.audit("inferref_run_engine", outcome)
    session.finalize_audit()
    usage = (
        {
            "usage.input_tokens": 100 * (trial_index + 1),
            "usage.output_tokens": 20 * (trial_index + 1),
        }
        if arm == "inferref_full"
        else None
    )
    return _process(
        session_root.parent,
        duration_ms=1000.0 * (trial_index + 1),
        usage=usage,
    )


def _valid_runner_evidence(
    agent: str, arm: str = "inferref_full"
) -> dict[str, object]:
    components = [
        {
            "role": "cli_executable",
            "name": f"{agent}.exe",
            "size": 123,
            "sha256": "a" * 64,
            "error": None,
        }
    ]
    policy: dict[str, object] = {"kind": agent, "policy_marker": "fixture"}
    evidence: dict[str, object] = {
        "kind": agent,
        "arm": arm,
        "mcp_server_configured": arm != "no_inferref",
        "checker_command": (
            [
                "python",
                "<trial_root>/check.py",
                "--engine",
                "<trial_root>/workspace/engine.py",
            ]
            if arm == "no_inferref"
            else None
        ),
        "command_components": {
            "before": components,
            "after_version": components,
            "after": components,
        },
        "components_unchanged": True,
        "argv_instance_sha256": "b" * 64,
        "argv_policy": policy,
        "argv_policy_sha256": _canonical_json_sha256(policy),
        "version_output": f"{agent} test-version",
        "external_files": None,
    }
    return evidence


def _valid_worker_evidence() -> dict[str, object]:
    policy = {
        "flags": ["-I", "-m"],
        "entry_module": "inferref.agent.evaluation_worker",
        "request_transport": "regular-file-json",
        "request_schema_version": "0.1",
        "request_sha256": "c" * 64,
    }
    return {
        "python_isolated": True,
        "entry_module": "inferref.agent.evaluation_worker",
        "launch_policy": policy,
        "launch_policy_sha256": _canonical_json_sha256(policy),
        "python_executable": {
            "name": "python.exe",
            "size": 103192,
            "sha256": "d" * 64,
        },
    }


def _requested_only_model(agent: str, model: str) -> dict[str, object]:
    return {
        "requested": model,
        "reported": None,
        "evidence_source": "unavailable",
        "matches_request": None,
        "identity_level": "requested_only",
        "provider_verified": False,
        "agent": agent,
    }


def test_evaluation_v03_versions_and_benchmark_compatibility(tmp_path: Path) -> None:
    assert EVALUATION_VERSION == "0.3"
    assert EVALUATION_READ_VERSIONS == ("0.2", "0.3")
    assert EVALUATION_REPORT_FORMAT == "inferref-agent-evaluation-report"
    assert EVALUATION_REPORT_READ_VERSIONS == ("0.2", "0.3")
    assert ATTESTATION_FORMAT == "inferref-agent-evaluation-attestation"
    assert ATTESTATION_VERSION == "0.6"
    assert ATTESTATION_READ_VERSIONS == ("0.5", "0.6")

    existing = _benchmark()
    assert existing.format_version == "0.2"
    manifest = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    manifest["format_version"] = "0.3"
    directory = tmp_path / "v03"
    directory.mkdir()
    for name in ("engine.py", "TASK.md"):
        (directory / name).write_bytes((BENCHMARK_PATH.parent / name).read_bytes())
    v03_path = directory / "benchmark.json"
    v03_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert EvaluationBenchmark.load(v03_path).format_version == "0.3"

    manifest["format_version"] = "0.4"
    v04_path = directory / "benchmark-v04.json"
    v04_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(AgentProtocolError):
        EvaluationBenchmark.load(v04_path)

    for version in ("0.2", "0.3"):
        path = tmp_path / f"report-{version}.json"
        path.write_text(
            json.dumps(
                {
                    "format": EVALUATION_REPORT_FORMAT,
                    "format_version": version,
                }
            ),
            encoding="utf-8",
        )
        assert load_evaluation_report(path)["format_version"] == version
    bad = tmp_path / "report-bad.json"
    bad.write_text(
        json.dumps({"format": EVALUATION_REPORT_FORMAT, "format_version": "0.4"}),
        encoding="utf-8",
    )
    with pytest.raises(AgentProtocolError):
        load_evaluation_report(bad)


def test_arm_resolution_and_cli_options(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from inferref.cli.main import build_parser, cmd_agent_evaluate

    assert resolve_arms(None, None) == (("inferref_full",), "full")
    assert resolve_arms(None, "status_only") == (
        ("inferref_status_only",),
        "status_only",
    )
    assert resolve_arms("inferref_full,no_inferref", None) == (
        ("inferref_full", "no_inferref"),
        "full",
    )
    assert resolve_arms(
        ("inferref_full", "inferref_full", "inferref_status_only"), None
    ) == (("inferref_full", "inferref_status_only"), "full")
    with pytest.raises(ValueError, match="invalid_arm_selection"):
        resolve_arms(("inferref_full",), "status_only")
    with pytest.raises(ValueError, match="invalid_arm_selection"):
        resolve_arms(("no_inferref",), "full")
    with pytest.raises(ValueError, match="invalid_arm_selection"):
        resolve_arms(("bogus",), None)
    with pytest.raises(ValueError, match="diagnostic_mode"):
        resolve_arms(None, "bogus")
    assert arm_diagnostic_mode("inferref_full") == "full"
    assert arm_diagnostic_mode("inferref_status_only") == "status_only"
    assert arm_diagnostic_mode("no_inferref") is None
    validate_repeat_options(1, False)
    with pytest.raises(ValueError, match="repeats"):
        validate_repeat_options(0, False)
    with pytest.raises(ValueError, match="randomize_order"):
        validate_repeat_options(1, "yes")  # type: ignore[arg-type]

    parser = build_parser()
    defaults = parser.parse_args(
        ["agent", "evaluate", "benchmark.json", "--report-dir", "report"]
    )
    assert defaults.arm == ["inferref_full"]
    assert defaults.arm_supplied is False
    assert defaults.diagnostic_mode == "full"
    assert defaults.diagnostic_mode_supplied is False
    assert defaults.repeats == 1
    assert defaults.randomize_order is False

    parsed = parser.parse_args(
        [
            "agent",
            "evaluate",
            "benchmark.json",
            "--report-dir",
            "report",
            "--arm",
            "inferref_full,no_inferref",
            "--arm",
            "inferref_status_only",
            "--repeats",
            "3",
            "--randomize-order",
            "--diagnostic-mode",
            "status_only",
        ]
    )
    assert parsed.arm == ["inferref_full", "no_inferref", "inferref_status_only"]
    assert parsed.arm_supplied is True
    assert parsed.diagnostic_mode == "status_only"
    assert parsed.diagnostic_mode_supplied is True
    assert parsed.repeats == 3
    assert parsed.randomize_order is True

    mismatch = parser.parse_args(
        [
            "agent",
            "evaluate",
            "benchmark.json",
            "--report-dir",
            "report",
            "--arm",
            "inferref_full",
            "--diagnostic-mode",
            "status_only",
        ]
    )
    assert cmd_agent_evaluate(mismatch) == 2
    assert "invalid_arm_selection" in capsys.readouterr().err

    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "agent",
                "evaluate",
                "benchmark.json",
                "--report-dir",
                "report",
                "--arm",
                "bogus",
            ]
        )
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "agent",
                "evaluate",
                "benchmark.json",
                "--report-dir",
                "report",
                "--repeats",
                "0",
            ]
        )


def test_no_inferref_command_and_config_have_no_mcp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmark = _benchmark()
    trial_root = tmp_path / "trial"
    workspace = prepare_workspace(benchmark, trial_root / "workspace")
    prompt = no_inferref_prompt(benchmark, trial_root)
    assert str((trial_root / "check.py").resolve()) in prompt
    assert str((workspace / "engine.py").resolve()) in prompt
    assert "You are running the no_inferref ablation arm." in prompt
    assert "No InferRef MCP tools are available." in prompt
    assert "The checker prints PASS or FAIL" in prompt
    assert (benchmark.directory / benchmark.task).read_text(encoding="utf-8").strip() in prompt

    codex_command = _agent_command(
        "codex",
        "gpt-5.6-sol",
        benchmark,
        workspace,
        trial_root / "session",
        trial_root / "audit.jsonl",
        executable=("codex",),
        arm="no_inferref",
        trial_root=trial_root,
        prompt=prompt,
    )
    rendered = " ".join(codex_command)
    assert "mcp_servers.inferref" not in rendered
    assert "evaluation_mcp" not in rendered
    assert codex_command[-1] == prompt

    claude_command = _agent_command(
        "claude",
        "opus",
        benchmark,
        workspace,
        trial_root / "session",
        trial_root / "audit.jsonl",
        executable=("claude",),
        arm="no_inferref",
        trial_root=trial_root,
        prompt=prompt,
    )
    claude_rendered = " ".join(claude_command)
    assert "--mcp-config" not in claude_command
    assert "--strict-mcp-config" not in claude_command
    assert "mcp__inferref" not in claude_rendered
    assert "evaluation_mcp" not in claude_rendered
    tools = claude_command[claude_command.index("--tools") + 1].split(",")
    assert tools == ["Read", "Edit", "Bash"]

    executable = tmp_path / "codex.exe"
    executable.write_bytes(b"codex-binary")
    monkeypatch.setattr(
        evaluation_host, "_agent_executable", lambda agent: [str(executable)]
    )
    monkeypatch.setattr(
        evaluation_host, "_agent_version", lambda command: "codex test"
    )

    def fake_run_process(
        command: list[str],
        *,
        cwd: Path,
        timeout_seconds: float,
        stdout_path: Path,
        stderr_path: Path,
    ) -> AgentProcessResult:
        del cwd, timeout_seconds
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        stdout_path.write_text(
            json.dumps({"type": "thread.started", "thread_id": "test"}) + "\n",
            encoding="utf-8",
        )
        stderr_path.write_text("", encoding="utf-8")
        return AgentProcessResult(
            command=tuple(command),
            exit_code=0,
            timed_out=False,
            duration_ms=1.0,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            stdout="",
            stderr="",
            usage={},
        )

    monkeypatch.setattr(evaluation_host, "_run_process", fake_run_process)
    result = run_agent_cli(
        "codex",
        "gpt-5.6-sol",
        benchmark,
        workspace,
        trial_root / "session",
        trial_root / "audit.jsonl",
        arm="no_inferref",
        trial_root=trial_root,
        prompt=prompt,
    )
    evidence = result.runner_evidence
    assert evidence["arm"] == "no_inferref"
    assert evidence["mcp_server_configured"] is False
    assert any("check.py" in item for item in evidence["checker_command"])
    assert _runner_evidence_valid(evidence, "no_inferref") is True
    assert _runner_evidence_valid(evidence, "inferref_full") is False
    assert "mcp_servers.inferref" not in json.dumps(evidence["argv_policy"])


def _checker_trial(tmp_path: Path) -> tuple[Path, Path, Path]:
    benchmark = _benchmark()
    trial_root = (tmp_path / "trial").resolve()
    workspace = prepare_workspace(benchmark, trial_root / "workspace")
    checker = trial_root / "check.py"
    checker.write_text(
        render_checker_script(
            kind=benchmark.kind,
            visible_case=benchmark.visible_case.to_dict(),
            max_engine_runs=benchmark.max_engine_runs,
            package_parent=Path(__file__).resolve().parents[2],
        ),
        encoding="utf-8",
    )
    os.chmod(checker, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    return trial_root, workspace, checker


def _run_checker(
    checker: Path, workspace: Path, engine: Path
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(checker), "--engine", str(engine)],
        cwd=workspace,
        capture_output=True,
        text=True,
        check=False,
    )


def test_no_inferref_checker_policy_and_sealed_audit(tmp_path: Path) -> None:
    trial_root, workspace, checker = _checker_trial(tmp_path)
    benchmark = _benchmark()
    assert not os.access(checker, os.W_OK)
    audit_path = trial_root / "audit.jsonl"

    outside = _run_checker(checker, workspace, tmp_path / "outside.py")
    assert outside.returncode == 3
    assert outside.stdout.splitlines() == ["ERROR: path_not_allowed"]
    audit = load_checker_audit(audit_path, max_engine_runs=benchmark.max_engine_runs)
    assert audit.valid
    assert audit.records[0]["tool"] == CHECKER_TOOL
    assert audit.records[0]["operation"] == "run_engine"
    assert audit.records[0]["status"] == "error"
    assert audit.records[0]["engine_runs"] == 0
    assert audit.records[0]["diagnostic_codes"] == ["path_not_allowed"]

    failed = _run_checker(checker, workspace, workspace / "engine.py")
    assert failed.returncode == 1
    assert failed.stdout.splitlines() == ["FAIL"]
    assert not (trial_root / "checker-runs").exists()
    forbidden = ("metrics", "first_failure", "shape", "holdout", "coordinate")
    assert all(word not in failed.stdout.lower() for word in forbidden)

    source = (workspace / "engine.py").read_text(encoding="utf-8")
    (workspace / "engine.py").write_text(
        source.replace(WRONG, FIXED), encoding="utf-8"
    )
    passed = _run_checker(checker, workspace, workspace / "engine.py")
    assert passed.returncode == 0
    assert passed.stdout.splitlines() == ["PASS"]
    assert all(word not in passed.stdout.lower() for word in forbidden)

    for _ in range(benchmark.max_engine_runs - 2):
        more = _run_checker(checker, workspace, workspace / "engine.py")
        assert more.returncode == 0
        assert more.stdout.splitlines() == ["PASS"]
    exhausted = _run_checker(checker, workspace, workspace / "engine.py")
    assert exhausted.returncode == 2
    assert exhausted.stdout.splitlines() == ["BUDGET_EXHAUSTED"]

    audit = load_checker_audit(audit_path, max_engine_runs=benchmark.max_engine_runs)
    assert audit.valid
    records = list(audit.records)
    assert [record["engine_runs"] for record in records] == [0, 1, 2, 3, 4, 4]
    assert records[-1]["diagnostic_codes"] == ["budget_exhausted"]
    assert records[-1]["status"] == "error"

    tampered = tmp_path / "tampered.jsonl"
    tampered.write_text(
        audit_path.read_text(encoding="utf-8").replace(
            '"engine_runs":1', '"engine_runs":2', 1
        ),
        encoding="utf-8",
    )
    assert not load_checker_audit(
        tampered, max_engine_runs=benchmark.max_engine_runs
    ).valid

    wrong_tool = tmp_path / "wrong-tool.jsonl"
    lines = audit_path.read_text(encoding="utf-8").splitlines(keepends=True)
    record = json.loads(lines[0])
    record["tool"] = "inferref_run_engine"
    wrong_tool.write_text(
        json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n" + lines[1],
        encoding="utf-8",
    )
    assert not load_checker_audit(
        wrong_tool, max_engine_runs=benchmark.max_engine_runs
    ).valid

    lock = trial_root / "audit.jsonl.lock"
    lock.write_text("locked", encoding="utf-8")
    locked = _run_checker(checker, workspace, workspace / "engine.py")
    assert locked.returncode == 3
    assert locked.stdout.splitlines() == ["ERROR: audit_invalid"]
    assert lock.is_file()
    lock.unlink()
    unlocked = _run_checker(checker, workspace, workspace / "engine.py")
    assert unlocked.returncode == 2
    assert unlocked.stdout.splitlines() == ["BUDGET_EXHAUSTED"]
    assert not lock.exists()


def test_no_inferref_evaluation_keeps_integrity_and_holdouts(
    tmp_path: Path,
) -> None:
    benchmark_path = _benchmark_copy(tmp_path, required_agent_passes=1)
    report_root = tmp_path / "report"
    report = evaluate_benchmark(
        benchmark_path,
        agents=("codex",),
        report_dir=report_root,
        driver=_all_arm_driver,
        arms=("no_inferref",),
    )
    assert report["status"] == "pass"
    assert report["acceptance"]["passed"] == 1
    assert report["acceptance"]["required_passes"] == 1
    assert report["arms"] == ["no_inferref"]
    assert report["repeats"] == 1
    assert report["randomize_order"] is False
    assert report["randomization_seed"] is None
    agent = report["agents"][0]
    assert agent["arm"] == "no_inferref"
    assert agent["trial_index"] == 0
    assert agent["randomized_position"] == 0
    assert agent["classification"] == "pass"
    assert agent["visible"]["historical_passed"] is True
    assert agent["visible"]["final"]["status"] == "pass"
    assert len(agent["holdouts"]) == 3
    assert all(item["status"] == "pass" for item in agent["holdouts"])
    trial_root = report_root / agent["trial_dir"]
    assert (trial_root / "check.py").is_file()
    assert (trial_root / "workspace" / "engine.py").is_file()
    assert (trial_root / "audit.jsonl").is_file()
    assert "no_inferref ablation arm" in agent["prompt"]

    attestation = json.loads(
        (report_root / "attestation.json").read_text(encoding="utf-8")
    )
    assert attestation["format_version"] == "0.6"
    assert attestation["arms"] == ["no_inferref"]
    assert attestation["agents"][0]["arm"] == "no_inferref"
    assert attestation["agents"][0]["prompt_sha256"] == hashlib.sha256(
        agent["prompt"].encode("utf-8")
    ).hexdigest()
    assert verify_attestation_digest(attestation) is True

    def tampering_driver(
        agent_name: str,
        model: str,
        benchmark: EvaluationBenchmark,
        workspace: Path,
        session_root: Path,
        audit_path: Path,
        **kwargs: object,
    ) -> AgentProcessResult:
        process = _all_arm_driver(
            agent_name,
            model,
            benchmark,
            workspace,
            session_root,
            audit_path,
            **kwargs,
        )
        (workspace / "TASK.md").write_text("tampered", encoding="utf-8")
        return process

    protected_report = evaluate_benchmark(
        benchmark_path,
        agents=("codex",),
        report_dir=tmp_path / "protected-report",
        driver=tampering_driver,
        arms=("no_inferref",),
    )
    assert protected_report["status"] == "fail"
    assert protected_report["agents"][0]["classification"] == "integrity_failure"


def test_repeats_randomization_aggregates_and_attestation_digest(
    tmp_path: Path,
) -> None:
    benchmark_path = _benchmark_copy(tmp_path, required_agent_passes=1)
    benchmark = EvaluationBenchmark.load(benchmark_path)
    arms = ARMS_ALL
    repeats = 3
    report_root = tmp_path / "report"
    report = evaluate_benchmark(
        benchmark_path,
        agents=("codex",),
        report_dir=report_root,
        driver=_all_arm_driver,
        arms=arms,
        repeats=repeats,
        randomize_order=True,
    )

    expected_seed = int.from_bytes(
        hashlib.sha256(
            f"{benchmark.id}:codex:{','.join(arms)}:{repeats}".encode()
        ).digest()[:8],
        "big",
    )
    assert report["randomization_seed"] == expected_seed
    assert report["randomize_order"] is True
    assert report["repeats"] == repeats
    assert report["arms"] == list(arms)
    base = [
        ("codex", arm, trial_index)
        for arm in arms
        for trial_index in range(repeats)
    ]
    random.Random(expected_seed).shuffle(base)
    observed = [
        (
            item["agent"],
            item["arm"],
            item["trial_index"],
            item["randomized_position"],
        )
        for item in report["agents"]
    ]
    assert observed == [
        (agent, arm, trial_index, position)
        for position, (agent, arm, trial_index) in enumerate(base)
    ]
    trial_dirs = {item["trial_dir"] for item in report["agents"]}
    assert len(trial_dirs) == repeats * len(arms)
    assert all((report_root / item["trial_dir"]).is_dir() for item in report["agents"])

    assert report["acceptance"]["required_passes"] == 9
    assert report["acceptance"]["passed"] == 9
    assert report["acceptance"]["arms"] == list(arms)
    assert report["acceptance"]["repeats"] == repeats
    assert report["acceptance"]["aggregates"] == report["aggregates"]
    assert report["status"] == "pass"
    assert len(report["aggregates"]) == len(arms)
    cells = {(item["agent"], item["arm"]): item for item in report["aggregates"]}
    for arm in arms:
        cell = cells[("codex", arm)]
        assert cell["benchmark"] == benchmark.id
        assert cell["trials"] == 3
        assert cell["passed"] == 3
        assert cell["pass_rate"] == 1.0
        assert cell["engine_runs"] == {"median": 3.0, "q1": 2.5, "q3": 3.5}
        assert cell["wall_seconds"] == {"median": 2.0, "q1": 1.5, "q3": 2.5}
        if arm == "inferref_full":
            assert cell["tokens"] == {
                "reported_trials": 3,
                "input": {"median": 200.0, "q1": 150.0, "q3": 250.0},
                "output": {"median": 40.0, "q1": 30.0, "q3": 50.0},
                "total": {"median": 240.0, "q1": 180.0, "q3": 300.0},
            }
        else:
            assert cell["tokens"] is None

    attestation = json.loads(
        (report_root / "attestation.json").read_text(encoding="utf-8")
    )
    assert attestation["format_version"] == "0.6"
    assert attestation["arms"] == list(arms)
    assert attestation["repeats"] == repeats
    assert attestation["randomize_order"] is True
    assert attestation["randomization_seed"] == expected_seed
    assert attestation["aggregates"] == report["aggregates"]
    assert len(attestation["agents"]) == repeats * len(arms)
    by_trial = {
        (item["arm"], item["trial_index"]): item for item in report["agents"]
    }
    for entry in attestation["agents"]:
        report_entry = by_trial[(entry["arm"], entry["trial_index"])]
        assert entry["randomized_position"] == report_entry["randomized_position"]
        assert entry["prompt_sha256"] == hashlib.sha256(
            report_entry["prompt"].encode("utf-8")
        ).hexdigest()
    assert attestation["report_json_sha256"] == hashlib.sha256(
        (report_root / "report.json").read_bytes()
    ).hexdigest()
    payload = {
        key: value
        for key, value in attestation.items()
        if key != "attestation_sha256"
    }
    assert attestation["attestation_sha256"] == _canonical_json_sha256(payload)
    assert verify_attestation_digest(attestation) is True

    tampered = json.loads(json.dumps(attestation))
    tampered["agents"][0]["prompt_sha256"] = "0" * 64
    assert verify_attestation_digest(tampered) is False
    tampered_status = json.loads(json.dumps(attestation))
    tampered_status["status"] = "fail"
    assert verify_attestation_digest(tampered_status) is False
    missing = json.loads(json.dumps(attestation))
    missing.pop("attestation_sha256")
    assert verify_attestation_digest(missing) is False
    assert verify_attestation_digest({"format_version": "0.5"}) is True
    assert (
        verify_attestation_digest(
            {
                "format": ATTESTATION_FORMAT,
                "format_version": "0.5",
                "attestation_level": "formal",
            }
        )
        is True
    )
    assert verify_attestation_digest({"format_version": "0.4"}) is False


def test_repeats_without_randomization_keep_seed_null(tmp_path: Path) -> None:
    benchmark_path = _benchmark_copy(tmp_path, required_agent_passes=1)
    report = evaluate_benchmark(
        benchmark_path,
        agents=("codex",),
        report_dir=tmp_path / "report",
        driver=_all_arm_driver,
        arms=("inferref_full",),
        repeats=2,
        randomize_order=False,
    )
    assert report["randomization_seed"] is None
    assert report["randomize_order"] is False
    assert report["repeats"] == 2
    assert report["acceptance"]["required_passes"] == 2
    assert report["acceptance"]["passed"] == 2
    assert report["status"] == "pass"
    assert [
        (item["arm"], item["trial_index"], item["randomized_position"])
        for item in report["agents"]
    ] == [
        ("inferref_full", 0, 0),
        ("inferref_full", 1, 1),
    ]
    order, seed = build_trial_order(
        benchmark_id="bench",
        agents=("codex",),
        arms=("inferref_full",),
        repeats=2,
        randomize_order=False,
    )
    assert seed is None
    assert [(item.trial_index, item.randomized_position) for item in order] == [
        (0, 0),
        (1, 1),
    ]
    assert randomization_seed("bench", ("codex",), ("inferref_full",), 2) == int.from_bytes(
        hashlib.sha256(b"bench:codex:inferref_full:2").digest()[:8], "big"
    )


def test_attestation_06_formal_refusal_and_no_inferref_runner_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmark_path = _benchmark_copy(tmp_path, required_agent_passes=1)
    report_root = tmp_path / "report"
    report = evaluate_benchmark(
        benchmark_path,
        agents=("codex",),
        report_dir=report_root,
        driver=_all_arm_driver,
        arms=("no_inferref",),
    )
    valid_runner = _valid_runner_evidence("codex", "no_inferref")
    assert _runner_evidence_valid(valid_runner, "no_inferref") is True
    bad_runner = {**valid_runner, "mcp_server_configured": True}
    assert _runner_evidence_valid(bad_runner, "no_inferref") is False
    missing_checker = {**valid_runner, "checker_command": None}
    assert _runner_evidence_valid(missing_checker, "no_inferref") is False

    report["agents"][0]["process"]["runner"] = valid_runner
    report["agents"][0]["process"]["model_evidence"] = _requested_only_model(
        "codex", report["agents"][0]["model"]
    )
    clean = {
        "commit": "a" * 40,
        "dirty": False,
        "status_sha256": hashlib.sha256(b"").hexdigest(),
        "git_diff_sha256": hashlib.sha256(b"").hexdigest(),
        "git_available": True,
    }
    runtime = {"python": "test"}
    formal = build_public_attestation(
        EvaluationBenchmark.load(benchmark_path),
        report,
        report_root=report_root,
        report_path=report_root / "report.json",
        runner_mode="isolated_builtin_cli_worker",
        repository_before=clean,
        repository_after=clean,
        repository_unchanged=True,
        evaluator_unchanged=True,
        benchmark_unchanged=True,
        runtime_before=runtime,
        runtime_after=runtime,
        runtime_unchanged=True,
        formal_worker_evidence=_valid_worker_evidence(),
    )
    assert formal["attestation_level"] == "formal"
    assert formal["agents"][0]["arm"] == "no_inferref"
    assert formal["agents"][0]["runner"]["mcp_server_configured"] is False
    assert verify_attestation_digest(formal) is True

    broken_report = json.loads(json.dumps(report))
    broken_report["agents"][0]["process"]["runner"] = bad_runner
    broken = build_public_attestation(
        EvaluationBenchmark.load(benchmark_path),
        broken_report,
        report_root=report_root,
        report_path=report_root / "report.json",
        runner_mode="isolated_builtin_cli_worker",
        repository_before=clean,
        repository_after=clean,
        repository_unchanged=True,
        evaluator_unchanged=True,
        benchmark_unchanged=True,
        runtime_before=runtime,
        runtime_after=runtime,
        runtime_unchanged=True,
        formal_worker_evidence=_valid_worker_evidence(),
    )
    assert broken["attestation_level"] == "development"
    assert verify_attestation_digest(broken) is True

    clean_iter = iter((clean, clean))
    monkeypatch.setattr(
        evaluation_host, "_repository_evidence", lambda path: next(clean_iter)
    )

    def invalid_audit_driver(
        agent: str,
        model: str,
        benchmark: EvaluationBenchmark,
        workspace: Path,
        session_root: Path,
        audit_path: Path,
        **kwargs: object,
    ) -> AgentProcessResult:
        process = _all_arm_driver(
            agent,
            model,
            benchmark,
            workspace,
            session_root,
            audit_path,
            **kwargs,
        )
        with audit_path.open("ab") as stream:
            stream.write(b"{torn\n")
        return AgentProcessResult(
            command=process.command,
            exit_code=process.exit_code,
            timed_out=process.timed_out,
            duration_ms=process.duration_ms,
            stdout_path=process.stdout_path,
            stderr_path=process.stderr_path,
            stdout=process.stdout,
            stderr=process.stderr,
            usage=process.usage,
            cli_version="codex test",
            runner_evidence=valid_runner,
            model_evidence=_requested_only_model("codex", model),
        )

    monkeypatch.setattr(evaluation_host, "run_agent_cli", invalid_audit_driver)
    public_path = tmp_path / "public.json"
    with pytest.raises(RuntimeError, match="changed during the run"):
        evaluation_host._evaluate_benchmark_core(
            benchmark_path,
            agents=("codex",),
            report_dir=tmp_path / "formal-report",
            arms=("no_inferref",),
            public_attestation=public_path,
            formal_worker_evidence=_valid_worker_evidence(),
        )
    assert not public_path.exists()


def test_report_02_read_compatibility_and_attestation_05(tmp_path: Path) -> None:
    benchmark_path = _benchmark_copy(tmp_path, required_agent_passes=1)
    benchmark = EvaluationBenchmark.load(benchmark_path)
    report_root = tmp_path / "report"
    report = evaluate_benchmark(
        benchmark_path,
        agents=("codex",),
        report_dir=report_root,
        driver=_all_arm_driver,
        arms=("inferref_full",),
    )
    legacy = json.loads(json.dumps(report))
    legacy["format_version"] = "0.2"
    for key in (
        "arms",
        "repeats",
        "randomize_order",
        "randomization_seed",
        "aggregates",
    ):
        legacy.pop(key, None)
    for key in ("arms", "repeats", "aggregates"):
        legacy["acceptance"].pop(key, None)
    for item in legacy["agents"]:
        for key in ("arm", "trial_index", "randomized_position", "trial_dir"):
            item.pop(key, None)
    legacy_path = tmp_path / "legacy-report.json"
    legacy_path.write_text(json.dumps(legacy, indent=2) + "\n", encoding="utf-8")
    loaded = load_evaluation_report(legacy_path)
    assert loaded["format_version"] == "0.2"

    attestation = build_public_attestation(
        benchmark,
        loaded,
        report_root=report_root,
        report_path=legacy_path,
        runner_mode="custom_driver",
    )
    assert attestation["format_version"] == "0.6"
    assert attestation["arms"] == ["inferref_full"]
    assert attestation["repeats"] == 1
    assert attestation["randomize_order"] is False
    assert attestation["randomization_seed"] is None
    assert attestation["aggregates"] == []
    assert attestation["agents"][0]["arm"] == "inferref_full"
    assert attestation["agents"][0]["trial_index"] == 0
    assert attestation["agents"][0]["randomized_position"] == 0
    assert attestation["agents"][0]["prompt_sha256"]
    assert verify_attestation_digest(attestation) is True
    assert verify_attestation_digest(
        {
            "format": ATTESTATION_FORMAT,
            "format_version": "0.5",
            "status": "pass",
        }
    ) is True


def test_percentile_stats_and_aggregate_helpers() -> None:
    assert percentile_stats([]) == {"median": None, "q1": None, "q3": None}
    assert percentile_stats([1.0, 2.0, 3.0]) == {
        "median": 2.0,
        "q1": 1.5,
        "q3": 2.5,
    }
    assert percentile_stats([1.23456789]) == {
        "median": 1.234568,
        "q1": 1.234568,
        "q3": 1.234568,
    }
    results = [
        {
            "agent": "codex",
            "arm": "no_inferref",
            "trial_index": 0,
            "randomized_position": 0,
            "status": "pass",
            "tool_audit": [
                {"tool": CHECKER_TOOL, "engine_runs": 1},
                {"tool": CHECKER_TOOL, "engine_runs": 2},
            ],
            "visible": {"runs": 2},
            "process": {"duration_ms": 1500.0, "usage": {}},
        },
        {
            "agent": "codex",
            "arm": "no_inferref",
            "trial_index": 1,
            "randomized_position": 1,
            "status": "fail",
            "tool_audit": [{"tool": CHECKER_TOOL, "engine_runs": 4}],
            "visible": {"runs": 1},
            "process": {
                "duration_ms": 500.0,
                "usage": {"usage.input_tokens": 10, "usage.output_tokens": 5},
            },
        },
    ]
    aggregates = aggregate_trials("bench", ("codex",), ("no_inferref",), results)
    assert aggregates == [
        {
            "benchmark": "bench",
            "agent": "codex",
            "arm": "no_inferref",
            "trials": 2,
            "passed": 1,
            "pass_rate": 0.5,
            "engine_runs": {"median": 3.0, "q1": 2.5, "q3": 3.5},
            "wall_seconds": {"median": 1.0, "q1": 0.75, "q3": 1.25},
            "tokens": {
                "reported_trials": 1,
                "input": {"median": 10.0, "q1": 10.0, "q3": 10.0},
                "output": {"median": 5.0, "q1": 5.0, "q3": 5.0},
                "total": {"median": 15.0, "q1": 15.0, "q3": 15.0},
            },
        }
    ]
    assert ARMS == ARMS_ALL
