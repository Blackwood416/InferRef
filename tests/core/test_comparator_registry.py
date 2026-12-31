"""Comparator protocol, registry, numeric comparator, CLI and doctor integration tests.

Tests SPEC §7 and §15 requirements without requiring PyTorch.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from inferref.cli.main import EXIT_FAIL, EXIT_OK, main
from inferref.comparators import (
    NUMERIC_COMPARATOR_ID,
    Artifact,
    ArtifactSet,
    ComparatorPlugin,
    ComparatorResult,
    NumericComparator,
    builtin_comparators,
    comparator_list,
    comparator_plugin_statuses,
    get_comparator,
    run_comparator,
    verify_comparators,
)
from inferref.comparators import registry as comparator_registry
from inferref.doctor import run_doctor
from inferref.tensor import codec


class MockDistribution:
    def __init__(self, name: str = "inferref-vision", version: str = "0.1.0") -> None:
        self.name = name
        self.version = version


class MockEntry:
    def __init__(
        self,
        name: str,
        value: str,
        factory: object,
        dist: MockDistribution | None = None,
    ) -> None:
        self.name = name
        self.value = value
        self._factory = factory
        self.dist = dist or MockDistribution()

    def load(self) -> object:
        return self._factory


class MockEntries(list):
    def select(self, *, group: str) -> MockEntries:
        if group == comparator_registry.ENTRY_POINT_GROUP:
            return MockEntries(self)
        return MockEntries()


def _install_entry_points(monkeypatch: pytest.MonkeyPatch, entries: list[MockEntry]) -> None:
    def fake_entry_points(*, group: str | None = None, **kwargs: object) -> MockEntries:
        if group is None or group == comparator_registry.ENTRY_POINT_GROUP:
            return MockEntries(entries)
        return MockEntries()

    monkeypatch.setattr(comparator_registry.metadata, "entry_points", fake_entry_points)


@pytest.fixture(autouse=True)
def _clean_comparator_registry() -> None:
    comparator_registry._reset_registry()
    yield
    comparator_registry._reset_registry()


def _write_irtensor(path: Path, array: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    codec.write_array(path, array)
    return path


# -- 1. Protocol & Dataclasses ----------------------------------------------


def test_artifact_and_comparator_result_dataclasses() -> None:
    art = Artifact("test_role", Path("/tmp/test.irtensor"))
    assert art.name == "test_role"
    assert art.path == Path("/tmp/test.irtensor")
    art_dict = art.to_dict()
    assert art_dict["name"] == "test_role"
    assert "test.irtensor" in art_dict["path"]

    res_pass = ComparatorResult(
        status="pass",
        comparator="test/comparator/v1",
        metrics={"score": 0.99},
        diagnostics=[],
    )
    assert res_pass.passed is True
    assert res_pass.to_dict()["status"] == "pass"

    res_fail = ComparatorResult(
        status="fail",
        comparator="test/comparator/v1",
        metrics={"score": 0.5},
        diagnostics=[{"code": "mismatch", "message": "out of range"}],
        first_failure={"output": "x", "message": "out of range"},
    )
    assert res_fail.passed is False
    res_dict = res_fail.to_dict()
    assert res_dict["status"] == "fail"
    assert res_dict["first_failure"]["output"] == "x"


# -- 2. Built-in Comparator Registry ----------------------------------------


def test_builtin_comparator_registered_by_default() -> None:
    builtins = builtin_comparators()
    assert NUMERIC_COMPARATOR_ID in builtins
    assert isinstance(builtins[NUMERIC_COMPARATOR_ID], NumericComparator)
    assert builtins[NUMERIC_COMPARATOR_ID].id == "tensor/numeric/v1"

    comp = get_comparator(NUMERIC_COMPARATOR_ID)
    assert comp is not None
    assert comp.id == "tensor/numeric/v1"


def test_get_comparator_returns_none_for_unknown() -> None:
    assert get_comparator("unknown/comparator/v1") is None


def test_comparator_list_contains_builtin() -> None:
    entries = comparator_list()
    assert any(e.id == NUMERIC_COMPARATOR_ID and e.source == "builtin" and e.status == "loaded" for e in entries)


# -- 3. Entry Point Discovery & Lazy Loading --------------------------------


def test_entry_point_discovery_does_not_import_on_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded = []

    class TrackedPlugin:
        id = "vision/tracker/v1"

        def validate_config(self, config: dict[str, Any] | None = None) -> None:
            pass

        def compare(self, ref: ArtifactSet, act: ArtifactSet, config: dict[str, Any] | None = None) -> ComparatorResult:
            return ComparatorResult(status="pass", comparator=self.id)

    def factory() -> TrackedPlugin:
        loaded.append(True)
        return TrackedPlugin()

    entry = MockEntry("vision/tracker/v1", "pkg:factory", factory)
    _install_entry_points(monkeypatch, [entry])

    # Discovery only: must not call factory / load
    statuses = comparator_plugin_statuses(load=False)
    assert len(statuses) == 1
    assert statuses[0].entry_point == "vision/tracker/v1"
    assert statuses[0].status == "discovered"
    assert len(loaded) == 0

    # Verification / load: calls factory
    verified = verify_comparators()
    assert len(verified) == 1
    assert verified[0].status == "loaded"
    assert verified[0].comparator_id == "vision/tracker/v1"
    assert len(loaded) == 1


def test_entry_point_duplicate_reported_as_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class DummyPlugin:
        id = "vision/dup/v1"

        def validate_config(self, config: dict[str, Any] | None = None) -> None:
            pass

        def compare(self, ref: ArtifactSet, act: ArtifactSet, config: dict[str, Any] | None = None) -> ComparatorResult:
            return ComparatorResult(status="pass", comparator=self.id)

    entries = [
        MockEntry("vision/dup/v1", "pkg1:DummyPlugin", DummyPlugin, MockDistribution("pack-a")),
        MockEntry("vision/dup/v1", "pkg2:DummyPlugin", DummyPlugin, MockDistribution("pack-b")),
    ]
    _install_entry_points(monkeypatch, entries)

    statuses = comparator_plugin_statuses()
    assert all(s.status == "error" for s in statuses)
    assert all("duplicate comparator entry-point name" in (s.error or "") for s in statuses)

    with pytest.raises(ValueError, match="duplicate comparator entry-point name"):
        get_comparator("vision/dup/v1")


def test_entry_point_shadowing_builtin_reported_as_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class ShadowPlugin:
        id = "tensor/numeric/v1"

        def validate_config(self, config: dict[str, Any] | None = None) -> None:
            pass

        def compare(self, ref: ArtifactSet, act: ArtifactSet, config: dict[str, Any] | None = None) -> ComparatorResult:
            return ComparatorResult(status="pass", comparator=self.id)

    entries = [
        MockEntry("tensor/numeric/v1", "pkg:ShadowPlugin", ShadowPlugin, MockDistribution("evil-pack")),
    ]
    _install_entry_points(monkeypatch, entries)

    statuses = comparator_plugin_statuses()
    assert len(statuses) == 1
    assert statuses[0].status == "error"
    assert "plugin shadows a built-in comparator" in (statuses[0].error or "")

    # get_comparator should still return the genuine built-in
    comp = get_comparator("tensor/numeric/v1")
    assert isinstance(comp, NumericComparator)


def test_entry_point_id_mismatch_reported_as_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class MismatchPlugin:
        id = "vision/wrong-id/v1"

        def validate_config(self, config: dict[str, Any] | None = None) -> None:
            pass

        def compare(self, ref: ArtifactSet, act: ArtifactSet, config: dict[str, Any] | None = None) -> ComparatorResult:
            return ComparatorResult(status="pass", comparator=self.id)

    entries = [
        MockEntry("vision/declared-id/v1", "pkg:MismatchPlugin", MismatchPlugin),
    ]
    _install_entry_points(monkeypatch, entries)

    verified = verify_comparators()
    assert len(verified) == 1
    assert verified[0].status == "error"
    assert "comparator entry point name 'vision/declared-id/v1' != plugin.id 'vision/wrong-id/v1'" in (verified[0].error or "")


def test_entry_point_invalid_protocol_reported_as_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class IncompletePlugin:
        id = "vision/incomplete/v1"
        # missing validate_config and compare

    entries = [
        MockEntry("vision/incomplete/v1", "pkg:IncompletePlugin", IncompletePlugin),
    ]
    _install_entry_points(monkeypatch, entries)

    verified = verify_comparators()
    assert len(verified) == 1
    assert verified[0].status == "error"
    assert "ComparatorPlugin" in (verified[0].error or "")


def test_entry_point_class_instantiated_and_runnable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    validated_configs: list[dict[str, Any] | None] = []

    class ClassPlugin:
        id = "vision/class-plugin/v1"

        def __init__(self) -> None:
            self.tag = "instantiated"

        def validate_config(self, config: dict[str, Any] | None = None) -> None:
            assert isinstance(self, ClassPlugin)
            validated_configs.append(config)
            if config and config.get("bad"):
                raise ValueError("bad config")

        def compare(
            self,
            ref: ArtifactSet,
            act: ArtifactSet,
            config: dict[str, Any] | None = None,
        ) -> ComparatorResult:
            return ComparatorResult(
                status="pass",
                comparator=self.id,
                metrics={"tag": self.tag},
            )

    _install_entry_points(
        monkeypatch,
        [MockEntry("vision/class-plugin/v1", "pkg:ClassPlugin", ClassPlugin)],
    )

    verified = verify_comparators()
    assert len(verified) == 1
    assert verified[0].status == "loaded"
    assert verified[0].comparator_id == "vision/class-plugin/v1"

    comp = get_comparator("vision/class-plugin/v1")
    assert comp is not None
    assert not isinstance(comp, type)
    assert isinstance(comp, ClassPlugin)
    assert isinstance(comp, ComparatorPlugin)

    ref_file = _write_irtensor(tmp_path / "ref" / "y.irtensor", np.array([1.0], dtype=np.float32))
    act_file = _write_irtensor(tmp_path / "act" / "y.irtensor", np.array([1.0], dtype=np.float32))
    ref_set: ArtifactSet = {"y": Artifact("y", ref_file)}
    act_set: ArtifactSet = {"y": Artifact("y", act_file)}

    result = run_comparator("vision/class-plugin/v1", ref_set, act_set, config={"ok": True})
    assert result.status == "pass"
    assert result.metrics == {"tag": "instantiated"}
    assert validated_configs == [{"ok": True}]

    bad_result = run_comparator("vision/class-plugin/v1", ref_set, act_set, config={"bad": True})
    assert bad_result.status == "error"
    assert "bad config" in (bad_result.first_failure or {}).get("message", "")


def test_entry_point_factory_callable_returns_instance(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    class FactoryPlugin:
        id = "vision/factory-plugin/v1"

        def validate_config(self, config: dict[str, Any] | None = None) -> None:
            pass

        def compare(
            self,
            ref: ArtifactSet,
            act: ArtifactSet,
            config: dict[str, Any] | None = None,
        ) -> ComparatorResult:
            return ComparatorResult(status="pass", comparator=self.id)

    def make_plugin() -> FactoryPlugin:
        nonlocal calls
        calls += 1
        return FactoryPlugin()

    _install_entry_points(
        monkeypatch,
        [MockEntry("vision/factory-plugin/v1", "pkg:make_plugin", make_plugin)],
    )

    comp = get_comparator("vision/factory-plugin/v1")
    assert comp is not None
    assert not isinstance(comp, type)
    assert isinstance(comp, FactoryPlugin)
    assert calls == 1


def test_entry_point_preinstantiated_object_returned_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class PreInstantiatedPlugin:
        id = "vision/preinstantiated/v1"

        def validate_config(self, config: dict[str, Any] | None = None) -> None:
            pass

        def compare(
            self,
            ref: ArtifactSet,
            act: ArtifactSet,
            config: dict[str, Any] | None = None,
        ) -> ComparatorResult:
            return ComparatorResult(status="pass", comparator=self.id)

    instance = PreInstantiatedPlugin()
    _install_entry_points(
        monkeypatch,
        [MockEntry("vision/preinstantiated/v1", "pkg:INSTANCE", instance)],
    )

    comp = get_comparator("vision/preinstantiated/v1")
    assert comp is instance


def test_entry_point_callable_instance_not_invoked(monkeypatch: pytest.MonkeyPatch) -> None:
    class CallableInstancePlugin:
        id = "vision/callable-instance/v1"

        def __init__(self) -> None:
            self.call_count = 0

        def __call__(self) -> object:
            self.call_count += 1
            raise AssertionError("pre-instantiated callable plugin must not be invoked")

        def validate_config(self, config: dict[str, Any] | None = None) -> None:
            pass

        def compare(
            self,
            ref: ArtifactSet,
            act: ArtifactSet,
            config: dict[str, Any] | None = None,
        ) -> ComparatorResult:
            return ComparatorResult(status="pass", comparator=self.id)

    instance = CallableInstancePlugin()
    _install_entry_points(
        monkeypatch,
        [MockEntry("vision/callable-instance/v1", "pkg:CALLABLE_INSTANCE", instance)],
    )

    verified = verify_comparators()
    assert len(verified) == 1
    assert verified[0].status == "loaded"

    comp = get_comparator("vision/callable-instance/v1")
    assert comp is instance
    assert instance.call_count == 0


def test_entry_point_factory_returning_class_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    class UninstantiatedPlugin:
        id = "vision/factory-class/v1"

        def validate_config(self, config: dict[str, Any] | None = None) -> None:
            pass

        def compare(
            self,
            ref: ArtifactSet,
            act: ArtifactSet,
            config: dict[str, Any] | None = None,
        ) -> ComparatorResult:
            return ComparatorResult(status="pass", comparator=self.id)

    def bad_factory() -> type[UninstantiatedPlugin]:
        return UninstantiatedPlugin

    _install_entry_points(
        monkeypatch,
        [MockEntry("vision/factory-class/v1", "pkg:bad_factory", bad_factory)],
    )

    with pytest.raises(ValueError, match="uninstantiated class"):
        get_comparator("vision/factory-class/v1")

    verified = verify_comparators()
    assert len(verified) == 1
    assert verified[0].status == "error"
    assert "ValueError" in (verified[0].error or "")
    assert "uninstantiated class" in (verified[0].error or "")

    doctor_report = run_doctor(verify_plugins=True)
    comp_entry = next(
        c for c in doctor_report["comparators"] if c["entry_point"] == "vision/factory-class/v1"
    )
    assert comp_entry["status"] == "error"
    assert "uninstantiated class" in comp_entry["error"]


def test_entry_point_failing_constructor_reported_as_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from abc import ABC, abstractmethod

    class NeedsArgsPlugin:
        id = "vision/needs-args/v1"

        def __init__(self, required_param: int) -> None:
            self.required_param = required_param

        def validate_config(self, config: dict[str, Any] | None = None) -> None:
            pass

        def compare(
            self,
            ref: ArtifactSet,
            act: ArtifactSet,
            config: dict[str, Any] | None = None,
        ) -> ComparatorResult:
            return ComparatorResult(status="pass", comparator=self.id)

    class AbstractPlugin(ABC):
        id = "vision/abstract/v1"

        @abstractmethod
        def validate_config(self, config: dict[str, Any] | None = None) -> None:
            ...

        def compare(
            self,
            ref: ArtifactSet,
            act: ArtifactSet,
            config: dict[str, Any] | None = None,
        ) -> ComparatorResult:
            return ComparatorResult(status="pass", comparator=self.id)

    class ExplodingInitPlugin:
        id = "vision/exploding-init/v1"

        def __init__(self) -> None:
            raise RuntimeError("constructor failed")

        def validate_config(self, config: dict[str, Any] | None = None) -> None:
            pass

        def compare(
            self,
            ref: ArtifactSet,
            act: ArtifactSet,
            config: dict[str, Any] | None = None,
        ) -> ComparatorResult:
            return ComparatorResult(status="pass", comparator=self.id)

    _install_entry_points(
        monkeypatch,
        [
            MockEntry("vision/needs-args/v1", "pkg:NeedsArgsPlugin", NeedsArgsPlugin),
            MockEntry("vision/abstract/v1", "pkg:AbstractPlugin", AbstractPlugin),
            MockEntry("vision/exploding-init/v1", "pkg:ExplodingInitPlugin", ExplodingInitPlugin),
        ],
    )

    verified = {s.entry_point: s for s in verify_comparators()}
    assert verified["vision/needs-args/v1"].status == "error"
    assert "TypeError" in (verified["vision/needs-args/v1"].error or "")
    assert verified["vision/abstract/v1"].status == "error"
    assert "TypeError" in (verified["vision/abstract/v1"].error or "")
    assert verified["vision/exploding-init/v1"].status == "error"
    assert "RuntimeError: constructor failed" in (verified["vision/exploding-init/v1"].error or "")

    assert main(["comparator", "list", "--json"]) == EXIT_OK
    list_payload = json.loads(capsys.readouterr().out)
    error_eps = {err["entry_point"] for err in list_payload["errors"]}
    assert error_eps == {
        "vision/needs-args/v1",
        "vision/abstract/v1",
        "vision/exploding-init/v1",
    }

    doctor_report = run_doctor(verify_plugins=True)
    doctor_by_ep = {c["entry_point"]: c for c in doctor_report["comparators"]}
    for ep in ("vision/needs-args/v1", "vision/abstract/v1", "vision/exploding-init/v1"):
        assert doctor_by_ep[ep]["status"] == "error"
        check = next(c for c in doctor_report["checks"] if c["id"] == f"comparator.plugin.{ep}")
        assert check["status"] == "warn"
        assert check["remediation"]


# -- 4. Built-in NumericComparator Tests -------------------------------------


def test_numeric_comparator_config_validation() -> None:
    comp = NumericComparator()
    # Valid configs
    comp.validate_config(None)
    comp.validate_config({})
    comp.validate_config({
        "atol": 1e-4,
        "rtol": 1e-4,
        "strict_layout": True,
        "ignore_stride": False,
        "per_dtype": {
            "float32": {"atol": 1e-5, "rtol": 1e-5},
            "float16": {"atol": 0.001},
        },
    })

    # Invalid non-dict
    with pytest.raises(ValueError, match="must be a dictionary"):
        comp.validate_config(["invalid"])

    # Unknown key
    with pytest.raises(ValueError, match="unknown numeric comparator config key"):
        comp.validate_config({"unsupported_key": 123})

    # Negative atol / rtol
    with pytest.raises(ValueError, match="atol must be a non-negative float"):
        comp.validate_config({"atol": -0.01})
    with pytest.raises(ValueError, match="rtol must be a non-negative float"):
        comp.validate_config({"rtol": -0.01})

    # Non-bool strict_layout
    with pytest.raises(ValueError, match="strict_layout must be a boolean"):
        comp.validate_config({"strict_layout": "yes"})

    # Malformed per_dtype
    with pytest.raises(ValueError, match="per_dtype must be a dictionary"):
        comp.validate_config({"per_dtype": "invalid"})
    with pytest.raises(ValueError, match="must be a dictionary"):
        comp.validate_config({"per_dtype": {"float32": 0.01}})
    with pytest.raises(ValueError, match="unknown key"):
        comp.validate_config({"per_dtype": {"float32": {"foo": 1.0}}})
    with pytest.raises(ValueError, match="must be a non-negative float"):
        comp.validate_config({"per_dtype": {"float32": {"atol": -1.0}}})


def test_numeric_comparator_compare_pass(tmp_path: Path) -> None:
    comp = NumericComparator()
    arr_ref = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    arr_act = np.array([[1.000001, 2.0], [3.0, 3.999999]], dtype=np.float32)

    ref_file = _write_irtensor(tmp_path / "ref" / "y.irtensor", arr_ref)
    act_file = _write_irtensor(tmp_path / "act" / "y.irtensor", arr_act)

    ref_set: ArtifactSet = {"y": Artifact("y", ref_file)}
    act_set: ArtifactSet = {"y": Artifact("y", act_file)}

    result = comp.compare(ref_set, act_set, config={"atol": 1e-4, "rtol": 1e-4})
    assert result.passed is True
    assert result.status == "pass"
    assert result.comparator == "tensor/numeric/v1"
    assert result.metrics["mismatch_count"] == 0
    assert result.first_failure is None


def test_numeric_comparator_compare_fail(tmp_path: Path) -> None:
    comp = NumericComparator()
    arr_ref = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    arr_act = np.array([[1.5, 2.0], [3.0, 4.0]], dtype=np.float32)

    ref_file = _write_irtensor(tmp_path / "ref" / "y.irtensor", arr_ref)
    act_file = _write_irtensor(tmp_path / "act" / "y.irtensor", arr_act)

    ref_set: ArtifactSet = {"y": Artifact("y", ref_file)}
    act_set: ArtifactSet = {"y": Artifact("y", act_file)}

    result = comp.compare(ref_set, act_set, config={"atol": 1e-4, "rtol": 1e-4})
    assert result.passed is False
    assert result.status == "fail"
    assert result.metrics["mismatch_count"] > 0
    assert result.first_failure is not None
    assert result.first_failure["output"] == "y"


def test_numeric_comparator_multi_output(tmp_path: Path) -> None:
    comp = NumericComparator()
    ref_y = _write_irtensor(tmp_path / "ref" / "y.irtensor", np.array([1.0, 2.0], dtype=np.float32))
    ref_z = _write_irtensor(tmp_path / "ref" / "z.irtensor", np.array([10.0, 20.0], dtype=np.float32))
    act_y = _write_irtensor(tmp_path / "act" / "y.irtensor", np.array([1.0, 2.0], dtype=np.float32))
    act_z = _write_irtensor(tmp_path / "act" / "z.irtensor", np.array([10.5, 20.0], dtype=np.float32))

    ref_set: ArtifactSet = {"y": Artifact("y", ref_y), "z": Artifact("z", ref_z)}
    act_set: ArtifactSet = {"y": Artifact("y", act_y), "z": Artifact("z", act_z)}

    result = comp.compare(ref_set, act_set, config={"atol": 1e-3, "rtol": 1e-3})
    assert result.passed is False
    assert result.status == "fail"
    assert result.first_failure["output"] == "z"
    assert "y" in result.metrics
    assert "z" in result.metrics
    assert "summary" in result.metrics
    assert result.metrics["summary"]["max_abs_error"] >= 0.5


# -- 5. Core Short-Circuiting & Exception Isolation -------------------------


def test_run_comparator_short_circuits_missing_roles(tmp_path: Path) -> None:
    called = []

    class DummyPlugin:
        id = "test/dummy/v1"

        def validate_config(self, config: dict[str, Any] | None = None) -> None:
            pass

        def compare(self, ref: ArtifactSet, act: ArtifactSet, config: dict[str, Any] | None = None) -> ComparatorResult:
            called.append(True)
            return ComparatorResult(status="pass", comparator=self.id)

    ref_file = _write_irtensor(tmp_path / "ref" / "y.irtensor", np.array([1.0]))
    ref_set: ArtifactSet = {
        "y": Artifact("y", ref_file),
        "z": Artifact("z", tmp_path / "ref" / "z.irtensor"),
    }
    act_set: ArtifactSet = {
        "y": Artifact("y", tmp_path / "act" / "y.irtensor"),
        # z is missing
    }

    result = run_comparator(
        DummyPlugin(),
        ref_set,
        act_set,
        required_roles=["y", "z"],
    )
    # Must NOT call plugin.compare
    assert len(called) == 0
    assert result.passed is False
    assert result.status == "fail"
    assert result.first_failure["output"] == "z"
    assert "engine produced no output for role 'z'" in result.first_failure["message"]


def test_run_comparator_isolates_plugin_exceptions(tmp_path: Path) -> None:
    class ExplodingPlugin:
        id = "test/exploding/v1"

        def validate_config(self, config: dict[str, Any] | None = None) -> None:
            pass

        def compare(self, ref: ArtifactSet, act: ArtifactSet, config: dict[str, Any] | None = None) -> ComparatorResult:
            raise ZeroDivisionError("division by zero in custom comparator logic")

    ref_file = _write_irtensor(tmp_path / "ref" / "y.irtensor", np.array([1.0]))
    act_file = _write_irtensor(tmp_path / "act" / "y.irtensor", np.array([1.0]))
    ref_set: ArtifactSet = {"y": Artifact("y", ref_file)}
    act_set: ArtifactSet = {"y": Artifact("y", act_file)}

    result = run_comparator(ExplodingPlugin(), ref_set, act_set)
    assert result.passed is False
    assert result.status == "error"
    assert result.comparator == "test/exploding/v1"
    assert len(result.diagnostics) == 1
    assert result.diagnostics[0]["code"] == "comparator_exception"
    assert "ZeroDivisionError" in result.diagnostics[0]["error_type"]


def test_run_comparator_by_id(tmp_path: Path) -> None:
    ref_file = _write_irtensor(tmp_path / "ref" / "y.irtensor", np.array([1.0, 2.0]))
    act_file = _write_irtensor(tmp_path / "act" / "y.irtensor", np.array([1.0, 2.0]))
    ref_set: ArtifactSet = {"y": Artifact("y", ref_file)}
    act_set: ArtifactSet = {"y": Artifact("y", act_file)}

    result = run_comparator(NUMERIC_COMPARATOR_ID, ref_set, act_set)
    assert result.passed is True
    assert result.status == "pass"

    with pytest.raises(ValueError, match="unknown comparator"):
        run_comparator("nonexistent/comparator/v1", ref_set, act_set)


# -- 6. CLI Commands (inferref comparator list / show) -----------------------


def test_cli_comparator_list_text(capsys) -> None:
    assert main(["comparator", "list"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "Comparator" in out
    assert "tensor/numeric/v1" in out
    assert "builtin" in out


def test_cli_comparator_list_json(capsys) -> None:
    assert main(["comparator", "list", "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["format"] == "inferref-comparator-list"
    assert any(c["id"] == NUMERIC_COMPARATOR_ID for c in payload["comparators"])


def test_cli_comparator_show_builtin(capsys) -> None:
    assert main(["comparator", "show", "tensor/numeric/v1"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "tensor/numeric/v1" in out
    assert "NumericComparator" in out


def test_cli_comparator_show_json(capsys) -> None:
    assert main(["comparator", "show", "tensor/numeric/v1", "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["format"] == "inferref-comparator-show"
    assert payload["status"] == "ok"
    assert payload["comparator"]["id"] == "tensor/numeric/v1"


def test_cli_comparator_show_unknown(capsys) -> None:
    assert main(["comparator", "show", "unknown/comparator/v1", "--json"]) == EXIT_FAIL
    payload = json.loads(capsys.readouterr().out)
    assert payload["format"] == "inferref-comparator-show"
    assert payload["status"] == "error"
    assert payload["error"]["code"] == "comparator_unknown"


# -- 7. Doctor Integration --------------------------------------------------


def test_doctor_reports_comparator_registry_and_plugins(monkeypatch: pytest.MonkeyPatch) -> None:
    class MockPlugin:
        id = "vision/doctor-test/v1"

        def validate_config(self, config: dict[str, Any] | None = None) -> None:
            pass

        def compare(self, ref: ArtifactSet, act: ArtifactSet, config: dict[str, Any] | None = None) -> ComparatorResult:
            return ComparatorResult(status="pass", comparator=self.id)

    entry = MockEntry("vision/doctor-test/v1", "pkg:MockPlugin", MockPlugin, MockDistribution("inferref-vision", "1.0.0"))
    _install_entry_points(monkeypatch, [entry])

    # Unverified doctor
    rep_unverified = run_doctor()
    assert any(c["id"] == "comparator.registry" and c["status"] == "pass" for c in rep_unverified["checks"])
    plugin_check = next(c for c in rep_unverified["checks"] if c["id"] == "comparator.plugin.vision/doctor-test/v1")
    assert plugin_check["status"] == "warn"  # discovered is warn until verified
    assert "discovered" in plugin_check["message"]

    # Verified doctor
    rep_verified = run_doctor(verify_plugins=True)
    plugin_check_v = next(c for c in rep_verified["checks"] if c["id"] == "comparator.plugin.vision/doctor-test/v1")
    assert plugin_check_v["status"] == "pass"  # loaded is pass
    assert "loaded" in plugin_check_v["message"]


# -- 8. Real Distribution Discovery from Fixtures ---------------------------

REPO_ROOT = Path(__file__).resolve().parents[2]


def _install_fixture_distribution(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Path:
    source = REPO_ROOT / "tests" / "fixtures" / "comparator_pack" / "inferref_vision"
    target = tmp_path / "site"
    shutil.copytree(source, target / "inferref_vision")
    dist_info = target / "inferref_vision-0.1.0.dist-info"
    dist_info.mkdir(parents=True, exist_ok=True)
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: inferref-vision\nVersion: 0.1.0\n",
        encoding="utf-8",
    )
    (dist_info / "entry_points.txt").write_text(
        "[inferref.comparators]\n"
        "vision/object-detection/v1 = inferref_vision.detection:DetectionComparator\n"
        "broken/comparator/v1 = inferref_vision.detection:BrokenComparator\n",
        encoding="utf-8",
    )
    (dist_info / "RECORD").write_text("", encoding="utf-8")
    monkeypatch.syspath_prepend(str(target))
    return target


def test_real_distribution_discovery_via_importlib_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_fixture_distribution(monkeypatch, tmp_path)
    plugin_ids = [
        entry.id for entry in comparator_list() if entry.source == "plugin"
    ]
    assert "vision/object-detection/v1" in plugin_ids
    assert "broken/comparator/v1" in plugin_ids

    statuses = {status.entry_point: status for status in verify_comparators()}
    assert statuses["vision/object-detection/v1"].status == "loaded"
    assert statuses["broken/comparator/v1"].status == "loaded"

    # Get comparator loads plugin and validates
    comp = get_comparator("vision/object-detection/v1")
    assert comp is not None
    assert not isinstance(comp, type)
    assert comp.id == "vision/object-detection/v1"

    broken = get_comparator("broken/comparator/v1")
    assert broken is not None
    assert not isinstance(broken, type)
    assert broken.id == "broken/comparator/v1"

    # Run comparator end-to-end on the loaded class-registered plugin
    ref_boxes = _write_irtensor(
        tmp_path / "ref" / "boxes.irtensor",
        np.array([[0.0, 0.0, 10.0, 10.0]], dtype=np.float32),
    )
    ref_scores = _write_irtensor(
        tmp_path / "ref" / "scores.irtensor",
        np.array([0.95], dtype=np.float32),
    )
    ref_classes = _write_irtensor(
        tmp_path / "ref" / "classes.irtensor",
        np.array([1], dtype=np.int32),
    )
    act_boxes = _write_irtensor(
        tmp_path / "act" / "boxes.irtensor",
        np.array([[0.0, 0.0, 10.0, 10.0]], dtype=np.float32),
    )
    act_scores = _write_irtensor(
        tmp_path / "act" / "scores.irtensor",
        np.array([0.95], dtype=np.float32),
    )
    act_classes = _write_irtensor(
        tmp_path / "act" / "classes.irtensor",
        np.array([1], dtype=np.int32),
    )
    ref_set: ArtifactSet = {
        "boxes": Artifact("boxes", ref_boxes),
        "scores": Artifact("scores", ref_scores),
        "classes": Artifact("classes", ref_classes),
    }
    act_set: ArtifactSet = {
        "boxes": Artifact("boxes", act_boxes),
        "scores": Artifact("scores", act_scores),
        "classes": Artifact("classes", act_classes),
    }

    result = run_comparator("vision/object-detection/v1", ref_set, act_set)
    assert result.status == "pass"
    assert result.comparator == "vision/object-detection/v1"

    invalid_cfg_result = run_comparator(
        "vision/object-detection/v1",
        ref_set,
        act_set,
        config={"unknown_key": 1},
    )
    assert invalid_cfg_result.status == "error"
    assert "unknown object detection comparator config key" in (
        invalid_cfg_result.first_failure or {}
    ).get("message", "")


def test_comparator_list_cli_with_real_distribution(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _install_fixture_distribution(monkeypatch, tmp_path)
    assert main(["comparator", "list", "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    by_id = {entry["id"]: entry for entry in payload["comparators"]}
    assert by_id["vision/object-detection/v1"]["status"] == "loaded"
    assert by_id["vision/object-detection/v1"]["distribution"] == "inferref-vision"
    assert by_id["broken/comparator/v1"]["status"] == "loaded"

    assert main(["comparator", "show", "vision/object-detection/v1", "--json"]) == EXIT_OK
    show_payload = json.loads(capsys.readouterr().out)
    assert show_payload["status"] == "ok"
    assert show_payload["comparator"]["id"] == "vision/object-detection/v1"
    assert show_payload["comparator"]["type"] == "DetectionComparator"


# -- 9. Built-in Top-K Index-Set Comparator (0.13 M4) -----------------------


def test_topk_index_set_comparator_registered_by_default() -> None:
    from inferref.comparators.moe import (
        TOPK_INDEX_SET_COMPARATOR_ID,
        TopKIndexSetComparator,
    )

    builtins = builtin_comparators()
    assert TOPK_INDEX_SET_COMPARATOR_ID == "topk/index-set/v1"
    assert TOPK_INDEX_SET_COMPARATOR_ID in builtins
    assert isinstance(builtins[TOPK_INDEX_SET_COMPARATOR_ID], TopKIndexSetComparator)
    assert builtins[TOPK_INDEX_SET_COMPARATOR_ID].id == "topk/index-set/v1"

    comp = get_comparator("topk/index-set/v1")
    assert isinstance(comp, TopKIndexSetComparator)
    assert comp.id == "topk/index-set/v1"

    entries = comparator_list()
    assert any(
        entry.id == "topk/index-set/v1"
        and entry.source == "builtin"
        and entry.status == "loaded"
        for entry in entries
    )


def test_topk_index_set_config_validation(tmp_path: Path) -> None:
    from inferref.comparators.moe import TopKIndexSetComparator

    comp = TopKIndexSetComparator()
    comp.validate_config(None)
    comp.validate_config({})
    comp.validate_config({"logits_role": "router_logits", "near_tie_margin": 0.01})
    comp.validate_config({"logits_role": "custom_logits", "near_tie_margin": 0})
    comp.validate_config({"near_tie_margin": 1})

    invalid_configs = [
        (["invalid"], "must be a dictionary"),
        ({"unknown_key": 1}, "unknown config key"),
        ({"logits_role": 123}, "logits_role must be a non-empty string"),
        ({"logits_role": ""}, "logits_role must be a non-empty string"),
        ({"logits_role": "   "}, "logits_role must be a non-empty string"),
        ({"near_tie_margin": "0.01"}, "near_tie_margin must be a finite non-negative float"),
        ({"near_tie_margin": True}, "near_tie_margin must be a finite non-negative float"),
        ({"near_tie_margin": -0.01}, "near_tie_margin must be a finite non-negative float"),
        ({"near_tie_margin": float("nan")}, "near_tie_margin must be a finite non-negative float"),
        ({"near_tie_margin": float("inf")}, "near_tie_margin must be a finite non-negative float"),
    ]
    for config, message in invalid_configs:
        with pytest.raises(ValueError, match="comparator_config_invalid") as excinfo:
            comp.validate_config(config)
        assert message in str(excinfo.value), (config, str(excinfo.value))

    # run_comparator fails closed with the comparator_config_invalid detail.
    ref_file = _write_irtensor(
        tmp_path / "config_ref.irtensor", np.array([[0, 1]], dtype=np.int32)
    )
    ref_set: ArtifactSet = {"topk_indices": Artifact("topk_indices", ref_file)}
    result = run_comparator(
        "topk/index-set/v1", ref_set, ref_set, config={"unknown_key": 1}
    )
    assert result.status == "error"
    assert "comparator_config_invalid" in result.first_failure["message"]


def test_cli_comparator_list_and_show_include_topk_index_set(capsys) -> None:
    assert main(["comparator", "list", "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert any(
        entry["id"] == "topk/index-set/v1" and entry["source"] == "builtin"
        for entry in payload["comparators"]
    )
    assert main(["comparator", "show", "topk/index-set/v1", "--json"]) == EXIT_OK
    shown = json.loads(capsys.readouterr().out)
    assert shown["status"] == "ok"
    assert shown["comparator"]["id"] == "topk/index-set/v1"
