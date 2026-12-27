"""Scenario executor, replay modes, and v0.1 run report (SPEC §6, §7)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from inferref.cli.main import EXIT_FAIL, EXIT_OK, main
from inferref.scenario import run_scenario
from inferref.tensor import codec

REPO_ROOT = Path(__file__).resolve().parents[2]
SCENARIO_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "scenarios" / "kv-chain"
COPY_ENGINE = REPO_ROOT / "tests" / "fixtures" / "adapters" / "copy_engine.py"


def _adapter(
    tmp_path: Path,
    *,
    dtypes: list[str] | None = None,
    features: list[str] | None = None,
    corruption: str | None = None,
) -> Path:
    payload: dict = {
        "format": "inferref-engine-adapter",
        "format_version": "0.2",
        "name": "kv-copy",
        "target_device": "cpu",
        "capabilities": {
            "device_types": ["cpu"],
            "dtypes": dtypes or ["float32"],
            "max_rank": 8,
            "features": features if features is not None else ["multiple_outputs"],
        },
        "command": ["{python}", str(COPY_ENGINE), "{testcase}", "{output}"],
    }
    if corruption is not None:
        payload["environment"] = {"INFERREF_ENGINE_STATE_CORRUPTION": corruption}
    path = tmp_path / "adapter.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _run_root(report: dict) -> Path:
    return Path(report["steps"][0]["run"]["testcase"]).parent.parent.parent


def test_reference_state_run_passes_with_expected_layout(tmp_path: Path) -> None:
    report = run_scenario(SCENARIO_FIXTURE, _adapter(tmp_path), tmp_path / "runs")
    assert report["format"] == "inferref-scenario-run"
    assert report["format_version"] == "0.1"
    assert report["status"] == "pass"
    assert report["accepted"] is True
    assert report["scenario"]["id"] == "kv-chain"
    assert report["adapter"] == {"id": "kv-copy", "name": "kv-copy"}
    assert report["state_mode"] == "reference"
    assert report["compare_state"] is False
    assert report["outputs"] == ["logits"]
    assert [step["status"] for step in report["steps"]] == ["pass", "pass", "pass"]
    assert all(
        step["state_status"] == "not_applicable" for step in report["steps"]
    )
    assert all("run_id" in step["run"] for step in report["steps"])

    run_root = _run_root(report)
    assert run_root.name.startswith("scenario-")
    assert (run_root / "inferref-scenario-run.json").is_file()
    assert (run_root / "state" / "kv" / "kv.irtensor").is_file()
    assert (run_root / "outputs" / "logits.irtensor").is_file()
    for step in report["steps"]:
        step_root = run_root / "steps" / step["id"]
        assert (step_root / "testcase" / "testcase.json").is_file()
        assert (step_root / "inferref-run.json").is_file()
        assert (step_root / "output").is_dir()


def test_engine_state_run_passes_and_compares_state(tmp_path: Path) -> None:
    report = run_scenario(
        SCENARIO_FIXTURE,
        _adapter(tmp_path),
        tmp_path / "runs",
        state_mode="engine",
        compare_state=True,
    )
    assert report["status"] == "pass"
    assert report["state_mode"] == "engine"
    assert report["compare_state"] is True
    assert [step["state_status"] for step in report["steps"]] == ["ok", "ok", "ok"]


@pytest.mark.parametrize(
    ("corruption", "expected"),
    [
        ("shape", "state_shape_mismatch"),
        ("dtype", "state_dtype_mismatch"),
        ("value", "state_mismatch"),
    ],
)
def test_engine_state_corruption_is_localized_with_compare_state(
    tmp_path: Path, corruption: str, expected: str
) -> None:
    report = run_scenario(
        SCENARIO_FIXTURE,
        _adapter(tmp_path, corruption=corruption),
        tmp_path / "runs",
        state_mode="engine",
        compare_state=True,
    )
    assert report["status"] == "fail"
    assert report["accepted"] is False
    assert len(report["steps"]) == 1
    step = report["steps"][0]
    assert step["id"] == "prefill"
    assert step["state_status"] == expected
    assert step["status"] == "mismatch"


def test_engine_state_value_corruption_surfaces_downstream_without_compare(
    tmp_path: Path,
) -> None:
    report = run_scenario(
        SCENARIO_FIXTURE,
        _adapter(tmp_path, corruption="value"),
        tmp_path / "runs",
        state_mode="engine",
        compare_state=False,
    )
    assert report["status"] == "fail"
    statuses = [step["status"] for step in report["steps"]]
    assert statuses == ["mismatch", "mismatch", "mismatch"]
    assert all(
        step["state_status"] == "not_compared" for step in report["steps"]
    )


def test_engine_state_missing_state_output_stops_chain(tmp_path: Path) -> None:
    report = run_scenario(
        SCENARIO_FIXTURE,
        _adapter(tmp_path, corruption="missing-state"),
        tmp_path / "runs",
        state_mode="engine",
        compare_state=True,
    )
    assert report["status"] == "error"
    assert report["accepted"] is False
    assert len(report["steps"]) == 1
    step = report["steps"][0]
    assert step["id"] == "prefill"
    assert step["status"] == "error"
    assert step["state_status"] == "state_missing"
    assert step["run"]["scenario_error"]["code"] == "scenario_state_missing"

    without_compare = run_scenario(
        SCENARIO_FIXTURE,
        _adapter(tmp_path, corruption="missing-state"),
        tmp_path / "runs-without-compare",
        state_mode="engine",
        compare_state=False,
    )
    assert without_compare["status"] == "error"
    assert len(without_compare["steps"]) == 1
    assert without_compare["steps"][0]["state_status"] == "state_missing"


def test_engine_state_unsupported_step_stops_chain(tmp_path: Path) -> None:
    adapter = _adapter(tmp_path, features=[])
    report = run_scenario(
        SCENARIO_FIXTURE,
        adapter,
        tmp_path / "runs",
        state_mode="engine",
        allow_unsupported=True,
    )
    assert report["status"] == "unsupported"
    assert report["accepted"] is True
    assert len(report["steps"]) == 1
    assert report["steps"][0]["status"] == "unsupported"

    strict = run_scenario(
        SCENARIO_FIXTURE, adapter, tmp_path / "strict", state_mode="engine"
    )
    assert strict["status"] == "fail"
    assert strict["accepted"] is False


def test_unbound_input_falls_back_to_embedded_payload(tmp_path: Path) -> None:
    report = run_scenario(SCENARIO_FIXTURE, _adapter(tmp_path), tmp_path / "runs")
    assert report["status"] == "pass"
    effective = (
        _run_root(report) / "steps" / "prefill" / "testcase"
    )
    manifest = json.loads(
        (effective / "testcase.json").read_text(encoding="utf-8")
    )
    scale = next(item for item in manifest["inputs"] if item["name"] == "scale")
    assert scale["payload"] == "inputs/scale.irtensor"
    assert (effective / scale["payload"]).is_file()
    embedded = codec.read(SCENARIO_FIXTURE / "cases" / "prefill" / "inputs" / "scale.irtensor")
    used = codec.read(effective / scale["payload"])
    assert used.shape == embedded.shape
    assert used.dtype == embedded.dtype


def test_effective_testcase_metadata_is_patched_for_bound_state(
    tmp_path: Path,
) -> None:
    report = run_scenario(SCENARIO_FIXTURE, _adapter(tmp_path), tmp_path / "runs")
    effective = _run_root(report) / "steps" / "decode-0" / "testcase"
    manifest = json.loads(
        (effective / "testcase.json").read_text(encoding="utf-8")
    )
    cache = next(item for item in manifest["inputs"] if item["name"] == "cache")
    assert cache["payload"] == "inputs/cache.irtensor"
    assert cache["shape"] == [1, 2, 6, 8]
    header = codec.read_header(effective / cache["payload"])
    assert list(header.shape) == [1, 2, 6, 8]
    assert header.dtype == "float32"


def test_unsupported_steps_aggregate_with_allow_unsupported(tmp_path: Path) -> None:
    adapter = _adapter(tmp_path, dtypes=["float16"])
    strict = run_scenario(SCENARIO_FIXTURE, adapter, tmp_path / "strict")
    assert strict["status"] == "fail"
    assert strict["accepted"] is False
    assert all(step["status"] == "unsupported" for step in strict["steps"])

    inventory = run_scenario(
        SCENARIO_FIXTURE, adapter, tmp_path / "inventory", allow_unsupported=True
    )
    assert inventory["status"] == "unsupported"
    assert inventory["accepted"] is True


def test_partial_status_for_mixed_pass_unsupported(tmp_path: Path) -> None:
    adapter = _adapter(tmp_path, features=[])
    report = run_scenario(
        SCENARIO_FIXTURE, adapter, tmp_path / "runs", allow_unsupported=True
    )
    assert report["status"] == "partial"
    assert report["accepted"] is True
    assert [step["status"] for step in report["steps"]] == [
        "unsupported",
        "pass",
        "pass",
    ]

    strict = run_scenario(SCENARIO_FIXTURE, adapter, tmp_path / "strict")
    assert strict["status"] == "fail"
    assert strict["accepted"] is False


def test_fail_fast_raises_on_infrastructure_exception(tmp_path: Path) -> None:
    adapter = _adapter(tmp_path)
    data = json.loads(adapter.read_text(encoding="utf-8"))
    data["cwd"] = "missing-directory"
    adapter.write_text(json.dumps(data), encoding="utf-8")

    report = run_scenario(SCENARIO_FIXTURE, adapter, tmp_path / "runs")
    assert report["status"] == "error"
    assert report["steps"][0]["status"] == "error"
    assert report["steps"][0]["run"]["status"] == "infrastructure_error"

    with pytest.raises(Exception, match="working directory"):
        run_scenario(SCENARIO_FIXTURE, adapter, tmp_path / "runs", fail_fast=True)


def test_scenario_run_rejects_bad_state_mode(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="state_mode"):
        run_scenario(
            SCENARIO_FIXTURE,
            _adapter(tmp_path),
            tmp_path / "runs",
            state_mode="session",
        )


def test_cli_scenario_run_exit_codes(tmp_path: Path, capsys) -> None:
    adapter = _adapter(tmp_path)
    assert (
        main(
            [
                "scenario",
                "run",
                str(SCENARIO_FIXTURE),
                "--adapter",
                str(adapter),
                "--runs-dir",
                str(tmp_path / "runs"),
                "--json",
            ]
        )
        == EXIT_OK
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "pass"
    assert payload["format"] == "inferref-scenario-run"

    corrupt = _adapter(tmp_path, corruption="value")
    assert (
        main(
            [
                "scenario",
                "run",
                str(SCENARIO_FIXTURE),
                "--adapter",
                str(corrupt),
                "--runs-dir",
                str(tmp_path / "failing-runs"),
                "--state-mode",
                "engine",
                "--compare-state",
                "--json",
            ]
        )
        == EXIT_FAIL
    )


def test_scenario_validation_gate_blocks_invalid_manifests(tmp_path: Path) -> None:
    import shutil

    scenario = tmp_path / "broken"
    shutil.copytree(SCENARIO_FIXTURE, scenario)
    data = json.loads((scenario / "scenario.json").read_text(encoding="utf-8"))
    data["steps"][0]["testcase"] = "../outside"
    (scenario / "scenario.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        run_scenario(scenario, _adapter(tmp_path), tmp_path / "runs")


def test_scenario_run_never_imports_torch(tmp_path: Path) -> None:
    """Core scenario execution works with torch hard-blocked (SPEC §12)."""

    script = r"""
import json, sys
from pathlib import Path

class TorchBlocker:
    FORBIDDEN = ("torch", "torchvision", "functorch")
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in self.FORBIDDEN:
            raise ImportError(f"torch is blocked for this test (tried {name!r})")
        return None

sys.meta_path.insert(0, TorchBlocker())
import json
from inferref.scenario import validate_scenario, run_scenario
from inferref.tensor import codec

scenario = Path(sys.argv[1])
adapter = Path(sys.argv[2])
runs = Path(sys.argv[3])
validation = validate_scenario(scenario)
assert validation["schema_valid"] and validation["runnable"]
report = run_scenario(scenario, adapter, runs, state_mode="engine", compare_state=True)
assert report["status"] == "pass", report["status"]
assert (runs / report["steps"][0]["run"]["testcase"]).is_dir()
print("scenario-without-torch: ok")
"""
    adapter = _adapter(tmp_path)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(SCENARIO_FIXTURE),
            str(adapter),
            str(tmp_path / "torch-free-runs"),
        ],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "scenario-without-torch: ok" in result.stdout


def _drift_scenario(
    tmp_path: Path,
    *,
    transform=None,
    missing_step: str | None = None,
    states: list[str] | None = None,
) -> Path:
    import shutil

    import numpy as np

    scenario = tmp_path / "drift-scenario"
    shutil.copytree(SCENARIO_FIXTURE, scenario)
    manifest = json.loads((scenario / "scenario.json").read_text(encoding="utf-8"))
    drift: dict = {"reference": "drift_reference"}
    if states is not None:
        drift["states"] = states
    manifest["drift"] = drift
    (scenario / "scenario.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    reference_root = scenario / "drift_reference" / "steps"
    for step in manifest["steps"]:
        outputs = step.get("bindings", {}).get("outputs", {})
        for role, target in outputs.items():
            if not target.startswith("state."):
                continue
            state = target[len("state.") :]
            if states is not None and state not in states:
                continue
            source = scenario / step["testcase"] / "reference" / f"{role}.irtensor"
            array = codec.read(source).as_float32().astype(np.float32)
            if transform is not None:
                array = transform(step["id"], state, array)
            codec.write_array(reference_root / step["id"] / f"{state}.irtensor", array)
    if missing_step is not None:
        (reference_root / missing_step / "kv.irtensor").unlink()
    return scenario


def test_scenario_drift_metrics_match_float64_oracle(tmp_path: Path) -> None:
    import numpy as np

    offsets = {"prefill": 1.0, "decode-0": 2.0, "decode-1": 3.0}
    scenario = _drift_scenario(
        tmp_path,
        transform=lambda step_id, _state, array: array + np.float32(offsets[step_id]),
    )
    report = run_scenario(scenario, _adapter(tmp_path), tmp_path / "runs")
    assert report["status"] == "pass"
    assert len(report["steps"]) == 3
    for step in report["steps"]:
        state = step["drift"]["kv"]
        assert set(state) == {"cosine_similarity", "max_abs_error", "l2_drift"}
        reference = codec.read(
            scenario / "drift_reference" / "steps" / step["id"] / "kv.irtensor"
        ).as_float32()
        # The state slot after each step is the testcase reference output.
        engine = codec.read(
            scenario / "cases" / step["id"] / "reference" / "cache_out.irtensor"
        ).as_float32()
        left = engine.astype(np.float64).reshape(-1)
        right = reference.astype(np.float64).reshape(-1)
        expected_cos = float(
            np.dot(left, right)
            / (np.linalg.norm(left) * np.linalg.norm(right))
        )
        expected_max = float(np.max(np.abs(left - right)))
        expected_l2 = float(np.sqrt(np.sum((left - right) ** 2)))
        assert state["cosine_similarity"] == pytest.approx(expected_cos)
        assert state["max_abs_error"] == pytest.approx(expected_max)
        assert state["l2_drift"] == pytest.approx(expected_l2)
        assert "diagnostic" not in state


def test_scenario_drift_nonfinite_reports_null_metrics_and_diagnostic(
    tmp_path: Path,
) -> None:
    import numpy as np

    def corrupt(step_id, _state, array):
        if step_id == "decode-0":
            array = array.copy()
            array.reshape(-1)[0] = np.nan
        return array

    scenario = _drift_scenario(tmp_path, transform=corrupt)
    report = run_scenario(scenario, _adapter(tmp_path), tmp_path / "runs")
    assert report["status"] == "pass"
    by_id = {step["id"]: step for step in report["steps"]}
    broken = by_id["decode-0"]["drift"]["kv"]
    assert broken["cosine_similarity"] is None
    assert broken["max_abs_error"] is None
    assert broken["l2_drift"] is None
    assert broken["diagnostic"]["code"] == "scenario_drift_nonfinite"
    assert by_id["prefill"]["drift"]["kv"]["cosine_similarity"] == pytest.approx(1.0)
    assert by_id["prefill"]["drift"]["kv"]["max_abs_error"] == 0.0


def test_scenario_drift_missing_reference_fails_closed(tmp_path: Path) -> None:
    from inferref.scenario import ScenarioError

    scenario = _drift_scenario(tmp_path, missing_step="decode-0")
    report = run_scenario(scenario, _adapter(tmp_path), tmp_path / "runs")
    assert report["status"] == "error"
    assert report["accepted"] is False
    assert [step["id"] for step in report["steps"]] == ["prefill", "decode-0"]
    error = report["steps"][-1]["run"]["scenario_error"]
    assert error["code"] == "scenario_drift_reference_missing"
    with pytest.raises(ScenarioError) as excinfo:
        run_scenario(
            scenario, _adapter(tmp_path), tmp_path / "runs-fail-fast", fail_fast=True
        )
    assert excinfo.value.issues[0]["code"] == "scenario_drift_reference_missing"


def test_scenario_without_drift_has_no_drift_fields(tmp_path: Path) -> None:
    report = run_scenario(SCENARIO_FIXTURE, _adapter(tmp_path), tmp_path / "runs")
    assert report["status"] == "pass"
    assert all("drift" not in step for step in report["steps"])


def test_scenario_drift_dequantizes_quantized_state(tmp_path: Path) -> None:
    import numpy as np

    from inferref.quantization import QuantizationSpec
    from inferref.scenario.run import _compute_step_drift
    from inferref.scenario.schema import Scenario, ScenarioDrift, ScenarioStep

    root = tmp_path / "scenario"
    (root / "drift_reference" / "steps" / "prefill").mkdir(parents=True)
    run_root = root / "run"
    testcase_root = run_root / "steps" / "prefill" / "testcase"
    (testcase_root / "quantization_parameters").mkdir(parents=True)
    (run_root / "state" / "kv").mkdir(parents=True)

    shape = (1, 1, 2, 2)
    spec = QuantizationSpec(logical_shape=shape, scale_value_id=1)
    codes = np.array([[[[1, -2], [3, -4]]]], dtype=np.int8)
    scale = np.array(0.5, dtype=np.float32)
    state_path = run_root / "state" / "kv" / "kv.irtensor"
    codec.write_array(state_path, codes, dtype="int8")
    codec.write_array(
        testcase_root / "quantization_parameters" / "v1.irtensor", scale
    )
    manifest = {
        "format": "inferref-testcase",
        "format_version": "0.4",
        "outputs": [
            {
                "name": "cache_out",
                "value_id": 2,
                "dtype": "int8",
                "shape": list(shape),
                "quantization": spec.to_dict(),
            }
        ],
        "quantization_parameters": [
            {
                "value_id": 1,
                "payload": "quantization_parameters/v1.irtensor",
                "dtype": "float32",
                "shape": [],
            }
        ],
    }
    (testcase_root / "testcase.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    reference = codes.astype(np.float32) * scale
    codec.write_array(
        root / "drift_reference" / "steps" / "prefill" / "kv.irtensor",
        reference,
    )
    scenario = Scenario(
        id="quantized-drift",
        source=root,
        drift=ScenarioDrift(reference="drift_reference", states=("kv",)),
    )
    step = ScenarioStep(
        id="prefill",
        testcase_ref="case",
        testcase=testcase_root,
        output_bindings={"cache_out": "state.kv"},
    )
    metrics = _compute_step_drift(
        scenario, step, {"kv": state_path}, run_root
    )["kv"]
    assert metrics["cosine_similarity"] == pytest.approx(1.0)
    assert metrics["max_abs_error"] == 0.0
    assert metrics["l2_drift"] == 0.0
    assert "diagnostic" not in metrics


@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_read_drift_state_reads_float_tensor_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dtype: str
) -> None:
    import numpy as np

    from inferref.scenario.run import _read_drift_state
    from inferref.scenario.schema import ScenarioStep

    path = tmp_path / f"kv_{dtype}.irtensor"
    arr = np.array([[1.25, -2.5], [3.0, 0.5]], dtype=np.float32 if dtype == "float32" else np.float16)
    codec.write_array(path, arr, dtype=dtype)

    step = ScenarioStep(
        id="prefill",
        testcase_ref="case",
        testcase=tmp_path,
        output_bindings={"cache_out": "state.kv"},
    )
    read_calls = 0
    real_read = codec.read

    def counting_read(*args, **kwargs):
        nonlocal read_calls
        read_calls += 1
        return real_read(*args, **kwargs)

    monkeypatch.setattr(codec, "read", counting_read)
    result = _read_drift_state(
        path, tmp_path, step, "kv", "scenario_drift_state_invalid", "state slot 'kv'"
    )
    assert read_calls == 1
    assert result.dtype == np.float32
    assert np.allclose(result, arr.astype(np.float32))


def test_run_scenario_validates_testcase_once_per_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import inferref.agent.executor as executor_mod
    import inferref.scenario.run as run_mod

    validate_calls: list[Path] = []
    real_require = run_mod.require_valid_testcase

    def counting_require(testcase_path, *args, **kwargs):
        validate_calls.append(Path(testcase_path).resolve())
        return real_require(testcase_path, *args, **kwargs)

    monkeypatch.setattr(run_mod, "require_valid_testcase", counting_require)
    monkeypatch.setattr(executor_mod, "require_valid_testcase", counting_require)

    report = run_scenario(SCENARIO_FIXTURE, _adapter(tmp_path), tmp_path / "runs")
    assert report["status"] == "pass"
    # kv-chain has 3 steps; each step should validate its effective testcase exactly once.
    assert len(report["steps"]) == 3
    assert len(validate_calls) == 3
    assert len(set(validate_calls)) == 3


def test_apply_output_bindings_parses_engine_manifest_once_and_skips_testcase_reread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    from inferref.compare.tolerance import TolerancePolicy
    from inferref.scenario.run import _apply_output_bindings
    from inferref.scenario.schema import ScenarioStep

    effective = tmp_path / "effective"
    (effective / "reference").mkdir(parents=True)
    engine_dir = tmp_path / "engine"
    (engine_dir / "outputs").mkdir(parents=True)
    run_root = tmp_path / "run"
    run_root.mkdir()

    manifest_outputs = []
    testcase_outputs = []
    bindings = {}
    for idx in range(6):
        name = f"out_{idx}"
        payload = f"outputs/{name}.irtensor"
        arr = np.array([float(idx)], dtype=np.float32)
        codec.write_array(engine_dir / payload, arr)
        codec.write_array(effective / "reference" / f"{name}.irtensor", arr)
        manifest_outputs.append({"name": name, "payload": payload})
        testcase_outputs.append({"name": name, "value_id": idx})
        bindings[name] = f"scenario.outputs.{name}"

    manifest_path = engine_dir / "manifest.json"
    manifest_path.write_text(json.dumps({"outputs": manifest_outputs}), encoding="utf-8")
    testcase_manifest = {"outputs": testcase_outputs}
    # Intentionally omit effective/testcase.json to prove manifest parameter skips re-reading it.

    step = ScenarioStep(
        id="multi",
        testcase_ref="case",
        testcase=effective,
        output_bindings=bindings,
    )

    manifest_reads = 0
    real_read_text = Path.read_text

    def counting_read_text(self: Path, *args, **kwargs):
        nonlocal manifest_reads
        if self == manifest_path:
            manifest_reads += 1
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counting_read_text)
    state_status, bindings_error = _apply_output_bindings(
        step,
        effective,
        engine_dir,
        run_root,
        {},
        state_mode="reference",
        compare_state=False,
        engine_ran=True,
        policy=TolerancePolicy(),
        ignore_stride=False,
        strict_layout=False,
        manifest=testcase_manifest,
    )
    assert state_status == "not_applicable"
    assert bindings_error is None
    assert manifest_reads == 1
    for idx in range(6):
        assert (run_root / "outputs" / f"out_{idx}.irtensor").is_file()


def test_find_engine_output_manifest_edge_cases(tmp_path: Path) -> None:
    from inferref.scenario.run import _find_engine_output, _load_engine_output_index

    engine_dir = tmp_path / "engine"
    (engine_dir / "outputs").mkdir(parents=True)
    first_file = engine_dir / "outputs" / "first.irtensor"
    second_file = engine_dir / "outputs" / "second.irtensor"
    candidate_file = engine_dir / "escaped.irtensor"
    fallback_file = engine_dir / "fallback.irtensor"
    for path in (first_file, second_file, candidate_file, fallback_file):
        path.write_bytes(b"data")

    (engine_dir / "manifest.json").write_text(
        json.dumps(
            {
                "outputs": [
                    {"name": "dup", "payload": None},
                    {"name": "dup", "payload": "outputs/first.irtensor"},
                    {"name": "dup", "payload": "outputs/second.irtensor"},
                    {"name": "escaped", "payload": "../outside.irtensor"},
                ]
            }
        ),
        encoding="utf-8",
    )

    index = _load_engine_output_index(engine_dir)
    assert index == {
        "dup": "outputs/first.irtensor",
        "escaped": "../outside.irtensor",
    }
    # First valid string payload wins for duplicate names.
    assert _find_engine_output(engine_dir, "dup", None, manifest_outputs=index) == first_file.resolve()
    # Direct helper call without manifest_outputs still works.
    assert _find_engine_output(engine_dir, "dup", None) == first_file.resolve()
    # PathBoundaryError on a matched manifest payload returns None without candidate fallback.
    assert _find_engine_output(engine_dir, "escaped", None, manifest_outputs=index) is None
    # Unlisted output falls back to candidate filename.
    assert _find_engine_output(engine_dir, "fallback", None, manifest_outputs=index) == fallback_file.resolve()

    # Malformed manifest.json falls back to candidate filenames.
    malformed_dir = tmp_path / "malformed"
    malformed_dir.mkdir()
    (malformed_dir / "manifest.json").write_text("{not valid json", encoding="utf-8")
    malformed_candidate = malformed_dir / "fallback.irtensor"
    malformed_candidate.write_bytes(b"data")
    assert _find_engine_output(malformed_dir, "fallback", None) == malformed_candidate.resolve()

