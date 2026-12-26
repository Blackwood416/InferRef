from __future__ import annotations

import html
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from inferref.agent.protocol import ENGINE_ADAPTER_FORMAT, ENGINE_ADAPTER_VERSION
from inferref.cli.main import EXIT_FAIL, EXIT_OK, main
from inferref.suite import load_suite, render_suite_report, run_suite, validate_suite
from inferref.tensor import codec

REPO_ROOT = Path(__file__).resolve().parents[2]
SCENARIO_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "scenarios" / "kv-chain"
COPY_ENGINE = REPO_ROOT / "tests" / "fixtures" / "adapters" / "copy_engine.py"


ENGINE = r"""
import json, sys
from pathlib import Path
import numpy as np
from inferref.tensor import codec
case, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
manifest = json.loads((case / 'testcase.json').read_text())
x = codec.read(case / manifest['inputs'][0]['payload']).as_comparable()
codec.write_array(out / 'out.irtensor', np.asarray(x + 1, dtype=np.float32))
"""


def _case(root: Path, *, contract: str | None = None) -> Path:
    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    inp = codec.write_array(root / "inputs" / "x.irtensor", x)
    out = codec.write_array(root / "reference" / "out.irtensor", x + 1)
    im = codec.read(inp).to_metadata()
    om = codec.read(out).to_metadata()
    manifest = {
        "format": "inferref-testcase",
        "format_version": "0.2",
        "name": "add-one",
        "reproducible": True,
        "inputs": [{"name": "x", "value_id": 1, "payload": "inputs/x.irtensor", **im}],
        "outputs": [
            {"name": "out", "value_id": 2, "payload": "reference/out.irtensor", **om}
        ],
        "nodes": [],
        "values": [{"id": 1, **im}, {"id": 2, **om}],
        "requirements": {
            "dtypes": ["float32"],
            "max_rank": 2,
            "features": [],
            **({"contracts": [contract]} if contract else {}),
        },
    }
    if contract:
        manifest["contracts"] = [contract]
    (root / "testcase.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def _fixture(
    tmp_path: Path,
    *,
    dtypes: list[str] | None = None,
    case_contract: str | None = None,
    adapter_contracts: list[str] | None = None,
):
    _case(tmp_path / "cases" / "add", contract=case_contract)
    suite = tmp_path / "suite.json"
    suite.write_text(
        json.dumps(
            {
                "format": "inferref-suite",
                "format_version": "0.1",
                "name": "tiny",
                "cases": [{"id": "add", "testcase": "cases/add", "tags": ["smoke"]}],
            }
        ),
        encoding="utf-8",
    )
    script = tmp_path / "engine.py"
    script.write_text(ENGINE, encoding="utf-8")
    adapter = tmp_path / "adapter.json"
    capabilities = {
        "device_types": ["cpu"],
        "dtypes": dtypes or ["float32"],
        "max_rank": 8,
        "features": [],
    }
    if adapter_contracts is not None:
        capabilities["contracts"] = adapter_contracts
    adapter.write_text(
        json.dumps(
            {
                "format": ENGINE_ADAPTER_FORMAT,
                "format_version": ENGINE_ADAPTER_VERSION,
                "name": "python",
                "target_device": "cpu",
                "capabilities": capabilities,
                "command": ["{python}", str(script), "{testcase}", "{output}"],
            }
        ),
        encoding="utf-8",
    )
    return suite, adapter


def test_suite_validate_and_run(tmp_path: Path) -> None:
    suite, adapter = _fixture(tmp_path)
    assert validate_suite(suite)["cases"] == 1
    report = run_suite(suite, adapter, tmp_path / "runs")
    assert report["status"] == "pass"
    assert report["counts"] == {"total": 1, "pass": 1, "unsupported": 0, "partial": 0, "failed": 0, "rejected": 0}


def test_suite_rejects_escape_and_preflights_unsupported(tmp_path: Path) -> None:
    suite, adapter = _fixture(tmp_path, dtypes=["float16"])
    report = run_suite(suite, adapter, tmp_path / "runs")
    assert report["status"] == "fail"
    assert report["cases"][0]["status"] == "unsupported"
    assert report["cases"][0]["run"]["execution"] is None

    data = json.loads(suite.read_text())
    data["cases"][0]["testcase"] = "../outside"
    suite.write_text(json.dumps(data))
    try:
        load_suite(suite)
    except ValueError as exc:
        assert "escape" in str(exc).lower() or "outside" in str(exc).lower()
    else:
        raise AssertionError("suite path escape was accepted")


def test_allow_unsupported_preserves_semantic_status(tmp_path: Path) -> None:
    suite, adapter = _fixture(tmp_path, dtypes=["float16"])
    report = run_suite(suite, adapter, tmp_path / "inventory", allow_unsupported=True)
    assert report["status"] == "unsupported"
    assert report["accepted"] is True
    assert report["exit_code_policy_satisfied"] is True
    assert report["counts"]["pass"] == 0


@pytest.mark.parametrize("version", ["0.1", "0.2"])
def test_legacy_report_counts_are_not_reinterpreted(tmp_path: Path, version: str) -> None:
    legacy = {
        "format": "inferref-suite-run", "format_version": version,
        "status": "fail", "accepted": False, "suite": {"name": "legacy"},
        "adapter": {"name": "old"}, "adapters": [], "cases": [],
        "counts": {"total": 1, "pass": 0, "unsupported": 1, "failed": 1},
    }
    report = render_suite_report(legacy, tmp_path / "report.html")
    assert report["format_version"] == "0.2"
    assert report["source_run_format_version"] == version
    assert report["counts"] == legacy["counts"]


@pytest.mark.parametrize("allow", [False, True])
def test_unsupported_counts_and_cli_policy(tmp_path: Path, capsys, allow: bool) -> None:
    suite, adapter = _fixture(tmp_path, dtypes=["int8"])
    args = ["suite", "run", str(suite), "--adapter", str(adapter),
            "--runs-dir", str(tmp_path / "runs"), "--json"]
    if allow:
        args.append("--allow-unsupported")
    assert main(args) == (EXIT_OK if allow else EXIT_FAIL)
    report = json.loads(capsys.readouterr().out)
    assert report["counts"] == {"total": 1, "pass": 0, "unsupported": 1,
                                 "partial": 0, "failed": 0, "rejected": int(not allow)}


@pytest.mark.parametrize("allow", [False, True])
def test_mixed_real_failure_and_unsupported_counts(tmp_path: Path, allow: bool) -> None:
    suite, adapter = _fixture(tmp_path)
    original = json.loads(adapter.read_text(encoding="utf-8"))
    adapters = [adapter]
    for name, script in [("mismatch", ENGINE.replace("x + 1", "x + 2")),
                         ("error", "raise RuntimeError('broken engine')"),
                         ("unsupported", ENGINE)]:
        data = json.loads(json.dumps(original))
        data["name"] = name
        data["command"] = ["{python}", "-c", script, "{testcase}", "{output}"]
        if name == "unsupported":
            data["capabilities"]["dtypes"] = ["int8"]
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        adapters.append(path)
    report = run_suite(suite, adapters, tmp_path / "runs", allow_unsupported=allow)
    assert report["accepted"] is False
    assert report["counts"] == {"total": 4, "pass": 1, "unsupported": 1,
                                 "partial": 0, "failed": 2, "rejected": 2 + int(not allow)}


def test_operation_contract_preflight_and_legacy_unchecked(tmp_path: Path) -> None:
    contract = "softmax/last-dim/v1"
    suite, unchecked = _fixture(tmp_path, case_contract=contract)
    unchecked_report = run_suite(suite, unchecked, tmp_path / "unchecked")
    assert unchecked_report["status"] == "pass"
    assert unchecked_report["cases"][0]["run"]["capability_status"] == "unchecked"

    adapter_data = json.loads(unchecked.read_text(encoding="utf-8"))
    adapter_data["capabilities"]["contracts"] = ["rmsnorm/last-dim/v1"]
    incompatible = tmp_path / "incompatible.adapter.json"
    incompatible.write_text(json.dumps(adapter_data), encoding="utf-8")
    unsupported = run_suite(suite, incompatible, tmp_path / "unsupported")
    run = unsupported["cases"][0]["run"]
    assert run["status"] == "unsupported"
    assert run["execution"] is None
    assert run["unsupported"] == [{"kind": "contract", "required": contract}]


def test_allow_unsupported_matrix_is_partial_when_some_cells_run(
    tmp_path: Path,
) -> None:
    suite, supported = _fixture(
        tmp_path,
        case_contract="softmax/last-dim/v1",
        adapter_contracts=["softmax/last-dim/v1"],
    )
    unsupported_data = json.loads(supported.read_text(encoding="utf-8"))
    unsupported_data["name"] = "unsupported"
    unsupported_data["capabilities"]["contracts"] = ["rmsnorm/last-dim/v1"]
    unsupported = tmp_path / "unsupported.adapter.json"
    unsupported.write_text(json.dumps(unsupported_data), encoding="utf-8")
    report = run_suite(
        suite,
        [supported, unsupported],
        tmp_path / "partial",
        allow_unsupported=True,
    )
    assert report["status"] == "partial"
    assert report["accepted"] is True
    assert report["counts"]["pass"] == 1
    assert report["counts"]["unsupported"] == 1


def test_suite_isolates_cell_configuration_errors(tmp_path: Path) -> None:
    suite, valid = _fixture(tmp_path)
    broken_data = json.loads(valid.read_text(encoding="utf-8"))
    broken_data["name"] = "broken"
    broken_data["cwd"] = "missing-directory"
    broken = tmp_path / "broken.adapter.json"
    broken.write_text(json.dumps(broken_data), encoding="utf-8")

    report = run_suite(suite, [broken, valid], tmp_path / "isolated")
    results = report["cases"][0]["results"]
    assert [item["status"] for item in results] == ["infrastructure_error", "pass"]
    assert results[0]["run"]["error"]["type"] == "AgentProtocolError"
    assert report["status"] == "fail"

    with pytest.raises(Exception, match="working directory"):
        run_suite(suite, broken, tmp_path / "fail-fast", fail_fast=True)


def test_suite_cli(tmp_path: Path, capsys) -> None:
    suite, adapter = _fixture(tmp_path)
    assert main(["suite", "validate", str(suite), "--json"]) == EXIT_OK
    capsys.readouterr()
    assert (
        main(
            [
                "suite",
                "run",
                str(suite),
                "--adapter",
                str(adapter),
                "--runs-dir",
                str(tmp_path / "cli-runs"),
                "--json",
            ]
        )
        == EXIT_OK
    )
    assert json.loads(capsys.readouterr().out)["status"] == "pass"


def test_suite_matrix_and_static_report(tmp_path: Path, capsys) -> None:
    suite, adapter = _fixture(tmp_path)
    second = tmp_path / "adapter-second.json"
    second.write_text(adapter.read_text(encoding="utf-8"), encoding="utf-8")

    report = run_suite(suite, [adapter, second], tmp_path / "matrix-runs")
    assert report["format_version"] == "0.3"
    assert report["counts"] == {"total": 2, "pass": 2, "unsupported": 0, "partial": 0, "failed": 0, "rejected": 0}
    adapter_ids = [item["id"] for item in report["adapters"]]
    assert adapter_ids == ["python", "python-2"]
    assert len(report["cases"][0]["results"]) == 2

    output = tmp_path / "report" / "index.html"
    rendered = render_suite_report(report, output)
    assert rendered["status"] == "pass"
    assert output.is_file()
    assert output.with_suffix(".json").is_file()
    assert adapter_ids[1] in output.read_text(encoding="utf-8")

    run_path = tmp_path / "matrix-runs" / "inferref-suite-run.json"
    assert (
        main(
            [
                "suite",
                "report",
                str(run_path),
                "--output",
                str(tmp_path / "cli-report.html"),
                "--json",
            ]
        )
        == EXIT_OK
    )
    assert json.loads(capsys.readouterr().out)["format"] == "inferref-suite-report"


@pytest.mark.parametrize(
    "case_id",
    [
        "../escape",
        "/absolute",
        "C:\\absolute",
        "a/b",
        "a\\b",
        ".",
        "..",
        "case.",
        "case ",
        "CON",
        "nul.txt",
        "LPT1",
    ],
)
def test_suite_rejects_nonportable_case_ids(tmp_path: Path, case_id: str) -> None:
    suite, _ = _fixture(tmp_path)
    data = json.loads(suite.read_text(encoding="utf-8"))
    data["cases"][0]["id"] = case_id
    suite.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        load_suite(suite)


def test_suite_rejects_casefold_collisions(tmp_path: Path) -> None:
    suite, _ = _fixture(tmp_path)
    data = json.loads(suite.read_text(encoding="utf-8"))
    data["cases"] = [
        {"id": "Case", "testcase": "cases/add"},
        {"id": "case", "testcase": "cases/add"},
    ]
    suite.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="collides"):
        load_suite(suite)


def test_suite_output_uses_hash_backed_contained_artifact_key(tmp_path: Path) -> None:
    suite, adapter = _fixture(tmp_path)
    runs = tmp_path / "runs"
    report = run_suite(suite, adapter, runs)
    output = Path(report["cases"][0]["run"]["output"]).resolve()
    assert output.is_relative_to(runs.resolve())
    assert "add-" in output.parent.name


def test_suite_validate_reports_schema_and_runnable(tmp_path: Path) -> None:
    suite, _ = _fixture(tmp_path)
    report = validate_suite(suite)
    assert report["schema_valid"] is True
    assert report["runnable"] is True
    assert report["status"] == "pass"
    assert report["non_runnable_cases"] == []
    assert report["cases"] == 1


def test_suite_validate_flags_non_reproducible_cases(tmp_path: Path) -> None:
    suite, _ = _fixture(tmp_path)
    case = tmp_path / "cases" / "add" / "testcase.json"
    data = json.loads(case.read_text(encoding="utf-8"))
    data["reproducible"] = False
    case.write_text(json.dumps(data), encoding="utf-8")

    strict = validate_suite(suite)
    assert strict["schema_valid"] is True
    assert strict["runnable"] is False
    assert strict["status"] == "fail"
    assert strict["non_runnable_cases"] == ["add"]

    inventory = validate_suite(suite, allow_nonreproducible=True)
    assert inventory["runnable"] is False
    assert inventory["allow_nonreproducible"] is True
    assert inventory["non_runnable_cases"] == ["add"]


def test_suite_validate_structural_failure_is_schema_invalid(tmp_path: Path) -> None:
    suite, _ = _fixture(tmp_path)
    data = json.loads(suite.read_text(encoding="utf-8"))
    data["cases"][0]["testcase"] = "../outside"
    suite.write_text(json.dumps(data), encoding="utf-8")

    report = validate_suite(suite)
    assert report["schema_valid"] is False
    assert report["runnable"] is False
    assert report["status"] == "fail"
    assert report["error"]


def test_suite_validate_cli_exit_code_follows_runnable_policy(
    tmp_path: Path, capsys
) -> None:
    suite, _ = _fixture(tmp_path)
    case = tmp_path / "cases" / "add" / "testcase.json"
    data = json.loads(case.read_text(encoding="utf-8"))
    data["reproducible"] = False
    case.write_text(json.dumps(data), encoding="utf-8")

    assert main(["suite", "validate", str(suite), "--json"]) == EXIT_FAIL
    capsys.readouterr()
    assert (
        main(["suite", "validate", str(suite), "--allow-nonreproducible", "--json"])
        == EXIT_OK
    )


def _scenario_fixture(tmp_path: Path, *, kind: str = "scenario") -> tuple[Path, Path]:
    suite_dir = tmp_path / "suite-scenario"
    (suite_dir / "scenarios").mkdir(parents=True)
    shutil.copytree(SCENARIO_FIXTURE, suite_dir / "scenarios" / "kv-chain")
    suite = suite_dir / "suite.json"
    suite.write_text(
        json.dumps(
            {
                "format": "inferref-suite",
                "format_version": "0.2",
                "name": "kv-corpus",
                "cases": [
                    {
                        "id": "kv-chain",
                        "kind": kind,
                        "testcase": "scenarios/kv-chain",
                        "tags": ["kv", "stateful"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    adapter = tmp_path / "adapter.json"
    adapter.write_text(
        json.dumps(
            {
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
        ),
        encoding="utf-8",
    )
    return suite, adapter


def test_suite_0_2_writer_emits_kind(tmp_path: Path) -> None:
    from inferref.suite.schema import Suite, SuiteCase

    suite = Suite(
        name="tiny",
        source=(tmp_path / "suite.json").resolve(),
        cases=(
            SuiteCase(
                id="kv-chain",
                testcase=(tmp_path / "scenarios" / "kv-chain").resolve(),
                kind="scenario",
            ),
        ),
    )
    data = suite.to_dict()
    assert data["format_version"] == "0.2"
    assert data["cases"][0]["kind"] == "scenario"


def test_suite_0_1_reads_without_kind(tmp_path: Path) -> None:
    suite, _ = _fixture(tmp_path)
    data = json.loads(suite.read_text(encoding="utf-8"))
    assert data["format_version"] == "0.1"
    loaded = load_suite(suite)
    assert loaded.cases[0].kind == "testcase"


def test_suite_scenario_cell_runs_and_report_renders_steps(tmp_path: Path) -> None:
    suite, adapter = _scenario_fixture(tmp_path)
    validation = validate_suite(suite)
    assert validation["schema_valid"] is True
    assert validation["runnable"] is True
    assert validation["non_runnable_cases"] == []

    report = run_suite(suite, adapter, tmp_path / "runs")
    assert report["status"] == "pass"
    assert report["format_version"] == "0.3"
    assert report["counts"] == {"total": 1, "pass": 1, "unsupported": 0, "partial": 0, "failed": 0, "rejected": 0}
    cell = report["cases"][0]["results"][0]
    assert cell["status"] == "pass"
    assert cell["run"]["format"] == "inferref-scenario-run"
    assert [step["id"] for step in cell["run"]["steps"]] == [
        "prefill",
        "decode-0",
        "decode-1",
    ]

    rendered = render_suite_report(report, tmp_path / "report.html")
    summary = rendered["matrix"][0]["engines"]["kv-copy"]
    assert summary["kind"] == "scenario"
    assert summary["step_counts"] == {"pass": 3}
    assert summary["first_failed_step"] is None
    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "steps: 3 pass" in html


def test_suite_report_renders_failed_scenario_steps(tmp_path: Path) -> None:
    suite, adapter = _scenario_fixture(tmp_path)
    data = json.loads(adapter.read_text(encoding="utf-8"))
    data["environment"] = {"INFERREF_ENGINE_STATE_CORRUPTION": "value"}
    adapter.write_text(json.dumps(data), encoding="utf-8")
    report = run_suite(
        suite,
        adapter,
        tmp_path / "runs",
    )
    cell = report["cases"][0]["results"][0]
    assert cell["status"] == "fail"
    assert report["counts"]["failed"] == 1
    rendered = render_suite_report(report, tmp_path / "report.html")
    summary = rendered["matrix"][0]["engines"]["kv-copy"]
    assert summary["first_failed_step"] == "prefill"
    assert summary["step_counts"]["mismatch"] == 3
    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "first failed step: prefill" in html


def test_suite_scenario_partial_with_allow_unsupported(tmp_path: Path) -> None:
    suite, adapter = _scenario_fixture(tmp_path)
    data = json.loads(adapter.read_text(encoding="utf-8"))
    data["capabilities"]["features"] = []
    adapter.write_text(json.dumps(data), encoding="utf-8")

    report = run_suite(suite, adapter, tmp_path / "runs", allow_unsupported=True)
    cell = report["cases"][0]["results"][0]
    assert cell["status"] == "partial"
    assert cell["accepted"] is True
    assert report["status"] == "partial"
    assert report["accepted"] is True

    strict = run_suite(suite, adapter, tmp_path / "strict")
    assert strict["status"] == "fail"
    assert strict["accepted"] is False
    assert strict["counts"]["partial"] == 1
    assert strict["counts"]["failed"] == 0
    assert strict["counts"]["rejected"] == 1
    assert report["counts"]["partial"] == 1
    assert report["counts"]["rejected"] == 0


def test_suite_scenario_all_unsupported_with_allow_unsupported(
    tmp_path: Path,
) -> None:
    suite, adapter = _scenario_fixture(tmp_path)
    data = json.loads(adapter.read_text(encoding="utf-8"))
    data["capabilities"]["dtypes"] = ["float16"]
    adapter.write_text(json.dumps(data), encoding="utf-8")

    report = run_suite(suite, adapter, tmp_path / "runs", allow_unsupported=True)
    assert report["status"] == "unsupported"
    assert report["accepted"] is True
    assert report["cases"][0]["results"][0]["status"] == "unsupported"
    assert report["cases"][0]["results"][0]["accepted"] is True
    strict = run_suite(suite, adapter, tmp_path / "strict")
    assert strict["counts"]["unsupported"] == 1
    assert strict["counts"]["failed"] == 0
    assert strict["counts"]["rejected"] == 1


def test_suite_report_sidecar_keeps_scenario_run_intact(tmp_path: Path) -> None:
    suite, adapter = _scenario_fixture(tmp_path)
    report = run_suite(suite, adapter, tmp_path / "runs")
    rendered = render_suite_report(report, tmp_path / "report.html")
    run_record = rendered["runs"]["kv-chain"]["kv-copy"]
    assert run_record["format"] == "inferref-scenario-run"
    assert [step["id"] for step in run_record["steps"]] == [
        "prefill",
        "decode-0",
        "decode-1",
    ]
    sidecar = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert sidecar["runs"]["kv-chain"]["kv-copy"]["format"] == "inferref-scenario-run"


def test_suite_rejects_invalid_kind(tmp_path: Path) -> None:
    suite, _ = _scenario_fixture(tmp_path, kind="benchmark")
    with pytest.raises(ValueError, match="kind"):
        load_suite(suite)


def test_suite_flags_non_reproducible_scenario_steps(tmp_path: Path) -> None:
    suite, _ = _scenario_fixture(tmp_path)
    testcase = tmp_path / "suite-scenario" / "scenarios" / "kv-chain"
    case = testcase / "cases" / "decode-0" / "testcase.json"
    data = json.loads(case.read_text(encoding="utf-8"))
    data["reproducible"] = False
    case.write_text(json.dumps(data), encoding="utf-8")

    validation = validate_suite(suite)
    assert validation["schema_valid"] is True
    assert validation["runnable"] is False
    assert validation["non_runnable_cases"] == ["kv-chain"]


def test_suite_scenario_path_escape_is_schema_invalid(tmp_path: Path) -> None:
    suite, _ = _scenario_fixture(tmp_path)
    data = json.loads(suite.read_text(encoding="utf-8"))
    data["cases"][0]["testcase"] = "../outside"
    suite.write_text(json.dumps(data), encoding="utf-8")
    report = validate_suite(suite)
    assert report["schema_valid"] is False
    assert report["status"] == "fail"


def test_report_requires_html_extension(tmp_path: Path) -> None:
    suite, adapter = _fixture(tmp_path)
    report = run_suite(suite, adapter, tmp_path / "runs")
    run_path = tmp_path / "suite-run.json"
    run_path.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match=r"\.html"):
        render_suite_report(run_path, tmp_path / "report.json")

    rendered = render_suite_report(run_path, tmp_path / "report.html")
    assert (tmp_path / "report.html").is_file()
    assert (tmp_path / "report.json").is_file()
    assert rendered["html"] == str((tmp_path / "report.html").resolve())
    assert rendered["json"] == str((tmp_path / "report.json").resolve())


def test_suite_report_escapes_all_dynamic_html_values(tmp_path: Path) -> None:
    markers = {
        "suite_name": '<b data-x="suite">suite</b>',
        "adapter_id": '<span id="aid">aid</span>',
        "adapter_name": '<i class="aname">aname</i>',
        "case_id": '<em data-k="cid">cid</em>',
        "tag": '<u data-t="tag">tag</u>',
        "step_id": '<mark data-step="id">step-0</mark>',
        "step_status": '<s data-step="status">bad-status</s>',
        "counts_pass": '<span data-c="pass">1</span>',
        "counts_total": '<span data-c="total">2</span>',
    }
    suite_run = {
        "format": "inferref-suite-run",
        "format_version": "0.3",
        "status": "fail",
        "accepted": False,
        "suite": {"name": markers["suite_name"]},
        "adapters": [
            {"id": markers["adapter_id"], "name": markers["adapter_name"]},
        ],
        "counts": {
            "pass": markers["counts_pass"],
            "total": markers["counts_total"],
        },
        "cases": [
            {
                "id": markers["case_id"],
                "tags": [markers["tag"], 42, None],
                "results": [
                    {
                        "adapter_id": markers["adapter_id"],
                        "status": "fail",
                        "run": {
                            "format": "inferref-scenario-run",
                            "duration_ms": 12.5,
                            "steps": [
                                {
                                    "id": markers["step_id"],
                                    "status": markers["step_status"],
                                }
                            ],
                        },
                    }
                ],
            }
        ],
    }

    output = tmp_path / "report.html"
    render_suite_report(suite_run, output)

    rendered_html = output.read_text(encoding="utf-8")
    for marker in markers.values():
        assert marker not in rendered_html
        assert html.escape(marker, quote=True) in rendered_html

    # Valid <br> separators between details entries remain intact.
    assert "<br>" in rendered_html
    assert "42, None" in rendered_html

    # JSON sidecar must remain unchanged and unescaped.
    sidecar = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar["counts"]["pass"] == markers["counts_pass"]
    assert sidecar["counts"]["total"] == markers["counts_total"]
    cell = sidecar["matrix"][0]["engines"][markers["adapter_id"]]
    assert cell["first_failed_step"] == markers["step_id"]
    assert markers["step_status"] in cell["step_counts"]


def test_suite_report_handles_non_string_json_values(tmp_path: Path) -> None:
    suite_run = {
        "format": "inferref-suite-run",
        "format_version": "0.3",
        "status": "pass",
        "accepted": True,
        "suite": {"name": 123},
        "adapters": [{"id": 1, "name": 2}],
        "counts": None,
        "cases": [
            {
                "id": 99,
                "tags": [10, None, "ok"],
                "results": [
                    {
                        "adapter_id": 1,
                        "status": "pass",
                        "run": {
                            "format": "inferref-scenario-run",
                            "steps": [{"id": 0, "status": "fail"}],
                        },
                    }
                ],
            }
        ],
    }

    output = tmp_path / "nonstring.html"
    render_suite_report(suite_run, output)
    rendered_html = output.read_text(encoding="utf-8")
    assert "<h1>123</h1>" in rendered_html
    assert "0/0 cells passed" in rendered_html
    assert "<th>2<small>1</small></th>" in rendered_html
    assert "<th>99<small>10, None, ok</small></th>" in rendered_html
    assert "first failed step: 0" in rendered_html


BATCH_BRIDGE = r"""
import json, os, sys
from pathlib import Path
import numpy as np
from inferref.tensor import codec


def run_one(case_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((case_dir / "testcase.json").read_text(encoding="utf-8"))
    x = codec.read(case_dir / manifest["inputs"][0]["payload"]).as_comparable()
    codec.write_array(out_dir / "out.irtensor", np.asarray(x + 1, dtype=np.float32))


if "--batch-manifest" in sys.argv:
    mp = Path(sys.argv[sys.argv.index("--batch-manifest") + 1])
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    if os.environ.get("BATCH_OMIT_RESULTS") == "1":
        raise SystemExit(0)
    items = []
    for item in manifest["items"]:
        run_one(Path(item["testcase_dir"]), Path(item["output_dir"]))
        items.append(
            {
                "id": item["id"],
                "status": "passed",
                "exit_code": 0,
                "testcase_dir": item["testcase_dir"],
                "output_dir": item["output_dir"],
                "error": None,
            }
        )
    (mp.parent / "batch-results.json").write_text(
        json.dumps(
            {
                "format": "inferref-batch-results",
                "format_version": "1.0",
                "items": items,
                "counts": {"total": len(items), "passed": len(items), "failed": 0},
            }
        ),
        encoding="utf-8",
    )
else:
    case_dir = Path(sys.argv[1]) if len(sys.argv) > 2 else Path(os.environ["INFERREF_TESTCASE"])
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(os.environ["INFERREF_OUTPUT"])
    run_one(case_dir, out_dir)
"""


def _write_batch_adapter(
    path: Path,
    script: Path,
    *,
    name: str = "batch-py",
    features: list[str] | None = None,
    command: list[str] | None = None,
    binary_paths: list[str] | None = None,
    environment: dict[str, str] | None = None,
    dtypes: list[str] | None = None,
) -> Path:
    doc: dict[str, object] = {
        "format": ENGINE_ADAPTER_FORMAT,
        "format_version": ENGINE_ADAPTER_VERSION,
        "name": name,
        "target_device": "cpu",
        "capabilities": {
            "device_types": ["cpu"],
            "dtypes": dtypes or ["float32"],
            "max_rank": 8,
            "features": ["batch_execution"] if features is None else features,
        },
        "command": ["{python}", str(script)] if command is None else command,
    }
    if binary_paths is not None:
        doc["binary_paths"] = binary_paths
    if environment is not None:
        doc["environment"] = environment
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_suite_batch_execution_runs_one_subprocess_hashes_once_and_validates_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    from inferref.agent import executor as executor_mod
    from inferref.alignment import hashing
    from inferref.compare import compare as compare_mod
    from inferref.suite import run as suite_run_mod

    hashing._BINARY_HASH_CACHE.clear()
    (tmp_path / "engine.bin").write_bytes(b"binary-payload" * 1024)
    script = tmp_path / "bridge.py"
    script.write_text(BATCH_BRIDGE, encoding="utf-8")
    adapter = _write_batch_adapter(
        tmp_path / "adapter.json",
        script,
        binary_paths=["engine.bin"],
    )

    cases_spec = []
    for idx in range(4):
        _case(tmp_path / "cases" / f"c{idx}")
        cases_spec.append({"id": f"c{idx}", "testcase": f"cases/c{idx}", "tags": ["batch"]})
    suite = tmp_path / "suite.json"
    suite.write_text(
        json.dumps(
            {
                "format": "inferref-suite",
                "format_version": "0.2",
                "name": "batch-suite",
                "cases": cases_spec,
            }
        ),
        encoding="utf-8",
    )

    counts = {"popen": 0, "sha256_file": 0, "require_valid_testcase": 0}
    orig_popen = subprocess.Popen
    orig_sha = hashing.sha256_file
    orig_req = suite_run_mod.require_valid_testcase

    def counted_popen(*args, **kwargs):
        counts["popen"] += 1
        return orig_popen(*args, **kwargs)

    def counted_sha(*args, **kwargs):
        counts["sha256_file"] += 1
        return orig_sha(*args, **kwargs)

    def counted_req(*args, **kwargs):
        counts["require_valid_testcase"] += 1
        return orig_req(*args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", counted_popen)
    monkeypatch.setattr(hashing, "sha256_file", counted_sha)
    monkeypatch.setattr(suite_run_mod, "require_valid_testcase", counted_req)
    monkeypatch.setattr(executor_mod, "require_valid_testcase", counted_req)
    monkeypatch.setattr(compare_mod, "require_valid_testcase", counted_req)

    runs_dir = tmp_path / "runs"
    report = run_suite(suite, adapter, runs_dir)

    assert report["format"] == "inferref-suite-run"
    assert report["format_version"] == "0.3"
    assert report["status"] == "pass"
    assert report["accepted"] is True
    assert report["counts"] == {
        "total": 4,
        "pass": 4,
        "unsupported": 0,
        "partial": 0,
        "failed": 0,
        "rejected": 0,
    }
    assert "adapter" in report
    assert [c["id"] for c in report["cases"]] == ["c0", "c1", "c2", "c3"]
    for case_rec in report["cases"]:
        assert case_rec["status"] == "pass"
        assert "run" in case_rec
        output_dir = Path(case_rec["run"]["output"])
        assert (output_dir / "inferref-run.json").is_file()
    assert counts == {"popen": 1, "sha256_file": 1, "require_valid_testcase": 4}


def test_suite_batch_mixed_scenarios_unsupported_and_non_batch_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from inferref.agent import executor as executor_mod
    from inferref.alignment import hashing
    from inferref.compare import compare as compare_mod
    from inferref.suite import run as suite_run_mod

    hashing._BINARY_HASH_CACHE.clear()
    (tmp_path / "engine.bin").write_bytes(b"mixed-binary" * 512)
    script = tmp_path / "bridge.py"
    script.write_text(BATCH_BRIDGE, encoding="utf-8")

    batch_adapter = _write_batch_adapter(
        tmp_path / "batch.json",
        script,
        name="batch-adapter",
        binary_paths=["engine.bin"],
    )
    # Require explicit contracts=[] so a testcase with a contract is unsupported
    batch_doc = json.loads(batch_adapter.read_text(encoding="utf-8"))
    batch_doc["capabilities"]["contracts"] = []
    batch_adapter.write_text(json.dumps(batch_doc), encoding="utf-8")

    seq_adapter = _write_batch_adapter(
        tmp_path / "seq.json",
        script,
        name="seq-adapter",
        features=[],
        command=["{python}", str(script), "{testcase}", "{output}"],
        binary_paths=["engine.bin"],
    )
    seq_doc = json.loads(seq_adapter.read_text(encoding="utf-8"))
    seq_doc["capabilities"]["contracts"] = []
    seq_adapter.write_text(json.dumps(seq_doc), encoding="utf-8")

    _case(tmp_path / "cases" / "ok1")
    _case(tmp_path / "cases" / "ok2")
    _case(tmp_path / "cases" / "unsupported", contract="softmax/last-dim/v1")

    suite = tmp_path / "suite.json"
    suite.write_text(
        json.dumps(
            {
                "format": "inferref-suite",
                "format_version": "0.2",
                "name": "mixed",
                "cases": [
                    {"id": "ok1", "testcase": "cases/ok1", "tags": ["t"]},
                    {"id": "unsupported", "testcase": "cases/unsupported", "tags": ["t"]},
                    {"id": "ok2", "testcase": "cases/ok2", "tags": ["t"]},
                ],
            }
        ),
        encoding="utf-8",
    )

    counts = {"sha256_file": 0, "require_valid_testcase": 0}
    orig_sha = hashing.sha256_file
    orig_req = suite_run_mod.require_valid_testcase

    def counted_sha(*args, **kwargs):
        counts["sha256_file"] += 1
        return orig_sha(*args, **kwargs)

    def counted_req(*args, **kwargs):
        counts["require_valid_testcase"] += 1
        return orig_req(*args, **kwargs)

    monkeypatch.setattr(hashing, "sha256_file", counted_sha)
    monkeypatch.setattr(suite_run_mod, "require_valid_testcase", counted_req)
    monkeypatch.setattr(executor_mod, "require_valid_testcase", counted_req)
    monkeypatch.setattr(compare_mod, "require_valid_testcase", counted_req)

    report = run_suite(
        suite, [batch_adapter, seq_adapter], tmp_path / "runs", allow_unsupported=True
    )
    assert report["status"] == "partial"
    assert report["accepted"] is True
    assert [c["id"] for c in report["cases"]] == ["ok1", "unsupported", "ok2"]
    assert [r["adapter_id"] for r in report["cases"][0]["results"]] == [
        "batch-adapter",
        "seq-adapter",
    ]
    assert report["counts"] == {
        "total": 6,
        "pass": 4,
        "unsupported": 2,
        "partial": 0,
        "failed": 0,
        "rejected": 0,
    }
    assert counts == {"sha256_file": 1, "require_valid_testcase": 3}


@pytest.mark.parametrize("mode", ["unsupported", "results_error"])
def test_suite_batch_fallback_on_unsupported_and_untrusted_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    from inferref.suite import run as suite_run_mod

    script = tmp_path / "bridge.py"
    script.write_text(BATCH_BRIDGE, encoding="utf-8")

    if mode == "unsupported":
        adapter = _write_batch_adapter(tmp_path / "adapter.json", script)
        monkeypatch.setattr(
            suite_run_mod,
            "execute_adapter_batch",
            lambda *a, **k: {
                "status": "unsupported",
                "results": [],
                "error": "batch unsupported",
            },
        )
    else:
        adapter = _write_batch_adapter(
            tmp_path / "adapter.json",
            script,
            environment={"BATCH_OMIT_RESULTS": "1"},
        )

    _case(tmp_path / "cases" / "a")
    _case(tmp_path / "cases" / "b")
    suite = tmp_path / "suite.json"
    suite.write_text(
        json.dumps(
            {
                "format": "inferref-suite",
                "format_version": "0.2",
                "name": "fallback",
                "cases": [
                    {"id": "a", "testcase": "cases/a"},
                    {"id": "b", "testcase": "cases/b"},
                ],
            }
        ),
        encoding="utf-8",
    )

    report = run_suite(suite, adapter, tmp_path / "runs")
    assert report["status"] == "pass"
    assert report["counts"]["pass"] == 2
    assert all(c["status"] == "pass" for c in report["cases"])


def test_suite_batch_fail_fast_bypasses_batching_and_stops_early(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from inferref.agent.protocol import AgentProtocolError
    from inferref.suite import run as suite_run_mod
    from inferref.suite.paths import artifact_key

    script = tmp_path / "bridge.py"
    script.write_text(BATCH_BRIDGE, encoding="utf-8")
    adapter = _write_batch_adapter(tmp_path / "adapter.json", script)

    _case(tmp_path / "cases" / "c0")
    c1 = _case(tmp_path / "cases" / "c1")
    _case(tmp_path / "cases" / "c2")

    # Make c1 non-reproducible so execute_adapter raises AgentProtocolError
    c1_manifest = json.loads((c1 / "testcase.json").read_text(encoding="utf-8"))
    c1_manifest["reproducible"] = False
    (c1 / "testcase.json").write_text(json.dumps(c1_manifest), encoding="utf-8")

    suite = tmp_path / "suite.json"
    suite.write_text(
        json.dumps(
            {
                "format": "inferref-suite",
                "format_version": "0.2",
                "name": "fail-fast",
                "cases": [
                    {"id": "c0", "testcase": "cases/c0"},
                    {"id": "c1", "testcase": "cases/c1"},
                    {"id": "c2", "testcase": "cases/c2"},
                ],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        suite_run_mod,
        "execute_adapter_batch",
        lambda *a, **k: pytest.fail("fail_fast=True must bypass execute_adapter_batch"),
    )

    runs_dir = tmp_path / "runs"
    with pytest.raises(AgentProtocolError, match="not independently reproducible"):
        run_suite(suite, adapter, runs_dir, fail_fast=True)

    # c0 ran, c1 failed before launch, c2 never ran
    adapter_dir = runs_dir / artifact_key("batch-py", fallback="adapter")
    assert (adapter_dir / artifact_key("c0", fallback="case")).exists()
    assert not (adapter_dir / artifact_key("c2", fallback="case")).exists()

