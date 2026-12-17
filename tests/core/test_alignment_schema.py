"""Alignment session v0.2 schema and store coverage."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from inferref.alignment.hashing import tree_sha256
from inferref.alignment.schema import (
    ALIGNMENT_FORMAT_VERSION,
    ALIGNMENT_READ_VERSIONS,
    AlignmentSchemaError,
    AlignmentSnapshot,
)
from inferref.alignment.store import AlignmentStore, AlignmentStoreError
from inferref.ir.graph import Graph
from inferref.ir.manifest import Manifest
from inferref.ir.operator import OperatorRecord
from inferref.ir.package import TracePackage
from inferref.ir.region import RegionRecord
from inferref.ir.tensor_value import CaptureInfo, TensorValueRecord
from inferref.ir.values import TensorRef
from inferref.tensor.codec import write_array

DIGEST_A = "a" * 64
DIGEST_B = "b" * 64


def _snapshot_dict(**overrides):
    data = {
        "format": "inferref-alignment",
        "format_version": ALIGNMENT_FORMAT_VERSION,
        "session_id": "al-schema-test",
        "created_at": "2026-12-17T00:00:00Z",
        "updated_at": "2026-12-17T00:00:00Z",
        "last_event_seq": 1,
        "source": {
            "trace": {
                "path": "/tmp/trace",
                "metadata_sha256": DIGEST_A,
            }
        },
        "target": {
            "model": "model",
            "engine": "engine",
            "adapter": {
                "path": "/tmp/adapter.json",
                "normalized_sha256": DIGEST_B,
            },
        },
        "scope": [],
        "required_fixture_kinds": ["reference_derived"],
        "status": "new",
        "boundaries": {},
        "narrowing": {},
        "classification": {},
        "metrics": {},
        "extensions": {},
    }
    data.update(overrides)
    return data


def _scenario_dir(tmp_path: Path) -> Path:
    scenario = tmp_path / "scenario"
    scenario.mkdir()
    (scenario / "scenario.json").write_text(
        json.dumps({"format": "inferref-scenario"}), encoding="utf-8"
    )
    (scenario / "marker.txt").write_text("one\n", encoding="utf-8")
    return scenario


def _real_trace_and_adapter(tmp_path: Path) -> tuple[Path, Path]:
    trace_dir = tmp_path / "trace"
    payloads = trace_dir / "payloads"
    payloads.mkdir(parents=True, exist_ok=True)
    write_array(payloads / "v1.irtensor", np.array([1.0, 2.0], dtype=np.float32))
    write_array(payloads / "v2.irtensor", np.array([2.0, 4.0], dtype=np.float32))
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
    ]
    graph.operators = [
        OperatorRecord(
            id=10,
            execution_index=0,
            op="double",
            result=TensorRef(2),
            positional_args=(TensorRef(1),),
        )
    ]
    graph.reindex()
    package = TracePackage(
        manifest=Manifest(),
        graph=graph,
        regions=[
            RegionRecord(id=1, name="double", node_ids=(10,), inputs=(1,), outputs=(2,))
        ],
        root=trace_dir,
    )
    package.save(trace_dir)
    adapter_path = tmp_path / "adapter.json"
    adapter_path.write_text(
        json.dumps(
            {
                "format": "inferref-engine-adapter",
                "format_version": "0.2",
                "name": "schema-engine",
                "target_device": "cpu",
                "capabilities": {"device_types": ["cpu"], "dtypes": ["float32"], "max_rank": 4},
                "command": ["echo", "{testcase}", "{output}"],
            }
        ),
        encoding="utf-8",
    )
    return trace_dir, adapter_path


def test_read_versions_include_v02_and_v01_to_dict_is_unchanged() -> None:
    assert ALIGNMENT_READ_VERSIONS == ("0.1", "0.2")
    snapshot = AlignmentSnapshot.from_dict(_snapshot_dict())
    payload = snapshot.to_dict()
    assert payload["format_version"] == "0.1"
    assert "session_version" not in payload
    assert "scenario" not in payload
    assert AlignmentSnapshot.from_dict(payload).to_dict() == payload


def test_v02_snapshot_roundtrip_requires_session_version_and_scenario() -> None:
    scenario = {"path": "/tmp/scenario", "tree_sha256": DIGEST_A}
    raw = _snapshot_dict(
        format_version="0.2",
        session_version="0.2",
        scenario=scenario,
    )
    snapshot = AlignmentSnapshot.from_dict(raw)
    payload = snapshot.to_dict()
    assert payload["format_version"] == "0.2"
    assert payload["session_version"] == "0.2"
    assert payload["scenario"] == scenario
    assert AlignmentSnapshot.from_dict(payload).to_dict() == payload


@pytest.mark.parametrize(
    "overrides",
    [
        {"scenario": {"path": "/tmp/scenario", "tree_sha256": DIGEST_A}},
        {"session_version": "0.2"},
        {
            "format_version": "0.2",
            "scenario": {"path": "/tmp/scenario", "tree_sha256": DIGEST_A},
        },
        {
            "format_version": "0.2",
            "session_version": "0.2",
        },
        {
            "format_version": "0.2",
            "session_version": "0.1",
            "scenario": {"path": "/tmp/scenario", "tree_sha256": DIGEST_A},
        },
        {
            "format_version": "0.2",
            "session_version": "0.2",
            "scenario": {"path": "/tmp/scenario"},
        },
        {
            "format_version": "0.2",
            "session_version": "0.2",
            "scenario": {"path": "/tmp/scenario", "tree_sha256": "not-a-digest"},
        },
        {
            "format_version": "0.2",
            "session_version": "0.2",
            "scenario": {
                "path": "/tmp/scenario",
                "tree_sha256": DIGEST_A,
                "extra": True,
            },
        },
    ],
)
def test_malformed_v02_and_v01_scenario_are_rejected(overrides) -> None:
    with pytest.raises(AlignmentSchemaError):
        AlignmentSnapshot.from_dict(_snapshot_dict(**overrides))


def test_store_initialize_scenario_path_creates_v02_and_preserves_on_load(
    tmp_path: Path,
) -> None:
    scenario = _scenario_dir(tmp_path)
    digest = tree_sha256(scenario)
    store = AlignmentStore.initialize(
        tmp_path / "session",
        trace_path=tmp_path / "trace.irtrace",
        adapter_path=tmp_path / "adapter.json",
        trace_metadata_digest=DIGEST_A,
        adapter_digest=DIGEST_B,
        scenario_path=scenario,
        target_model="model",
        target_engine="engine",
    )
    snapshot = store.snapshot
    assert snapshot.format_version == "0.2"
    assert snapshot.session_version == "0.2"
    assert snapshot.scenario == {
        "path": str(scenario.resolve()),
        "tree_sha256": digest,
    }
    assert store.events[0].data["snapshot"]["session_version"] == "0.2"

    store.commit_event(
        {
            "event": "boundary_verified",
            "data": {"boundary": "step:0", "name": "step:0", "state_sha256": DIGEST_A},
        }
    )
    loaded = AlignmentStore.load(
        store.root, validate_artifacts=False, refresh_external=False
    )
    assert loaded.snapshot.session_version == "0.2"
    assert loaded.snapshot.scenario == snapshot.scenario
    assert loaded.snapshot.boundaries["step:0"]["state"] == "verified"
    assert loaded.snapshot.boundaries["step:0"]["state_sha256"] == DIGEST_A
    loaded.persist_snapshot()
    reloaded = AlignmentStore.load(
        store.root, validate_artifacts=False, refresh_external=False
    )
    assert reloaded.snapshot.scenario == snapshot.scenario
    assert reloaded.snapshot.format_version == "0.2"


def test_store_initialize_scenario_mapping_computes_digest_and_v01_without_scenario(
    tmp_path: Path,
) -> None:
    scenario = _scenario_dir(tmp_path)
    digest = tree_sha256(scenario)
    store = AlignmentStore.initialize(
        tmp_path / "v2-mapping",
        trace_path=tmp_path / "trace.irtrace",
        adapter_path=tmp_path / "adapter.json",
        trace_metadata_digest=DIGEST_A,
        adapter_digest=DIGEST_B,
        scenario={"path": str(scenario)},
    )
    assert store.snapshot.scenario == {
        "path": str(scenario.resolve()),
        "tree_sha256": digest,
    }
    v1 = AlignmentStore.initialize(
        tmp_path / "v1",
        trace_path=tmp_path / "trace.irtrace",
        adapter_path=tmp_path / "adapter.json",
        trace_metadata_digest=DIGEST_A,
        adapter_digest=DIGEST_B,
    )
    assert v1.snapshot.format_version == "0.1"
    assert v1.snapshot.session_version is None
    assert v1.snapshot.scenario is None
    assert "scenario" not in json.loads(
        (v1.root / "alignment.json").read_text(encoding="utf-8")
    )


def test_store_initialize_rejects_invalid_scenario_inputs(tmp_path: Path) -> None:
    with pytest.raises(AlignmentStoreError):
        AlignmentStore.initialize(
            tmp_path / "missing",
            trace_path=tmp_path / "trace.irtrace",
            adapter_path=tmp_path / "adapter.json",
            trace_metadata_digest=DIGEST_A,
            adapter_digest=DIGEST_B,
            scenario_path=tmp_path / "does-not-exist",
        )
    with pytest.raises(AlignmentStoreError):
        AlignmentStore.initialize(
            tmp_path / "digest-only",
            trace_path=tmp_path / "trace.irtrace",
            adapter_path=tmp_path / "adapter.json",
            trace_metadata_digest=DIGEST_A,
            adapter_digest=DIGEST_B,
            scenario_digest=DIGEST_A,
        )
    with pytest.raises(AlignmentStoreError):
        AlignmentStore.initialize(
            tmp_path / "null-path",
            trace_path=tmp_path / "trace.irtrace",
            adapter_path=tmp_path / "adapter.json",
            trace_metadata_digest=DIGEST_A,
            adapter_digest=DIGEST_B,
            scenario={"path": None},
        )
    scenario = _scenario_dir(tmp_path)
    with pytest.raises(AlignmentStoreError):
        AlignmentStore.initialize(
            tmp_path / "bad-digest",
            trace_path=tmp_path / "trace.irtrace",
            adapter_path=tmp_path / "adapter.json",
            trace_metadata_digest=DIGEST_A,
            adapter_digest=DIGEST_B,
            scenario={"path": str(scenario), "tree_sha256": DIGEST_A},
        )


def test_refresh_external_drift_marks_v02_stale_when_scenario_changes(
    tmp_path: Path,
) -> None:
    trace_dir, adapter_path = _real_trace_and_adapter(tmp_path)
    scenario = _scenario_dir(tmp_path)
    store = AlignmentStore.initialize(
        tmp_path / "drift-session",
        trace_path=trace_dir,
        adapter_path=adapter_path,
        scenario_path=scenario,
    )
    store.commit_event(
        {
            "event": "boundary_verified",
            "data": {"boundary": "step:0", "name": "step:0"},
        }
    )
    loaded = AlignmentStore.load(store.root)
    assert loaded.snapshot.status != "stale"

    (scenario / "marker.txt").write_text("two\n", encoding="utf-8")
    assert loaded.refresh_external_drift() is True
    assert loaded.snapshot.status == "stale"
    assert loaded.snapshot.boundaries["step:0"]["state"] == "stale"
