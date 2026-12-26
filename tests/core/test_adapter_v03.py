"""Engine Adapter v0.3: binary fingerprints and opt-in build hook."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from inferref.agent.build import run_adapter_build
from inferref.agent.executor import execute_adapter
from inferref.agent.path_policy import MCPPathPolicy
from inferref.agent.protocol import (
    ENGINE_ADAPTER_FORMAT,
    ENGINE_ADAPTER_READ_VERSIONS,
    ENGINE_ADAPTER_VERSION,
    AgentProtocolError,
    EngineAdapter,
)
from inferref.agent.service import run_engine
from inferref.alignment.hashing import (
    HashingError,
    binary_paths_fingerprint,
    canonical_json_sha256,
    normalize_adapter,
    sha256_file,
)
from inferref.alignment.runner import resolve_engine_identity
from inferref.alignment.schema import _validate_engine_identity
from inferref.tensor import codec
from inferref.testcase.requirements import derive_requirements

DEFAULT_CAPABILITIES: dict[str, Any] = {
    "device_types": ["cpu"],
    "dtypes": ["float32"],
    "max_rank": 4,
    "features": [],
}


def _document(
    *,
    format_version: str = "0.3",
    target_device: str | None = "cpu",
    capabilities: dict[str, Any] | None = None,
    include_capabilities: bool = True,
    binary_paths: Any = None,
    build: Any = None,
    cwd: str | None = None,
    command: list[str] | None = None,
    max_output_chars: int | None = None,
) -> dict[str, Any]:
    document: dict[str, Any] = {
        "format": ENGINE_ADAPTER_FORMAT,
        "format_version": format_version,
        "name": "v03-probe",
        "command": command
        or ["{python}", "-c", "pass", "{testcase}", "{output}"],
    }
    if include_capabilities:
        document["target_device"] = target_device
        document["capabilities"] = (
            DEFAULT_CAPABILITIES if capabilities is None else capabilities
        )
    if cwd is not None:
        document["cwd"] = cwd
    if max_output_chars is not None:
        document["max_output_chars"] = max_output_chars
    if binary_paths is not None:
        document["binary_paths"] = binary_paths
    if build is not None:
        document["build"] = build
    return document


def _write_adapter(
    root: Path,
    *,
    name: str = "adapter.json",
    **kwargs: Any,
) -> EngineAdapter:
    root.mkdir(parents=True, exist_ok=True)
    path = root / name
    path.write_text(json.dumps(_document(**kwargs)), encoding="utf-8")
    return EngineAdapter.load(path)


def _simple_testcase(root: Path) -> Path:
    x = np.asarray([[1.0, 2.0]], dtype=np.float32)
    inp = codec.write_array(root / "inputs" / "x.irtensor", x)
    out = codec.write_array(root / "reference" / "out.irtensor", x)
    im = codec.read(inp).to_metadata()
    om = codec.read(out).to_metadata()
    manifest = {
        "format": "inferref-testcase",
        "format_version": "0.2",
        "name": "identity",
        "reproducible": True,
        "inputs": [{"name": "x", "value_id": 1, "payload": "inputs/x.irtensor", **im}],
        "outputs": [
            {"name": "out", "value_id": 2, "payload": "reference/out.irtensor", **om}
        ],
        "nodes": [],
        "values": [{"id": 1, **im}, {"id": 2, **om}],
    }
    manifest["requirements"] = derive_requirements(manifest)
    (root / "testcase.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


COPY_ENGINE = (
    "import shutil, sys; from pathlib import Path; "
    "shutil.copytree(Path(sys.argv[1]) / 'reference', Path(sys.argv[2]), "
    "dirs_exist_ok=True)"
)


def test_adapter_v03_constants_and_read_versions() -> None:
    assert ENGINE_ADAPTER_VERSION == "0.3"
    assert ENGINE_ADAPTER_READ_VERSIONS == ("0.1", "0.2", "0.3")


def test_v03_adapter_loads_binary_paths_and_build_roundtrip(tmp_path: Path) -> None:
    adapter = _write_adapter(
        tmp_path,
        binary_paths=["build/engine.dll", "build/lib.dll"],
        build={
            "argv": ["{python}", "-m", "build", "{adapter_dir}"],
            "cwd": "build",
            "timeout_s": 12.5,
        },
    )

    assert adapter.format_version == "0.3"
    assert adapter.binary_paths == ("build/engine.dll", "build/lib.dll")
    assert adapter.build == {
        "argv": ["{python}", "-m", "build", "{adapter_dir}"],
        "cwd": "build",
        "timeout_s": 12.5,
    }
    assert adapter.target_device == "cpu"
    assert adapter.capabilities is not None

    payload = adapter.to_dict()
    assert payload["binary_paths"] == ["build/engine.dll", "build/lib.dll"]
    assert payload["build"] == {
        "argv": ["{python}", "-m", "build", "{adapter_dir}"],
        "cwd": "build",
        "timeout_s": 12.5,
    }

    roundtrip_path = tmp_path / "roundtrip.json"
    roundtrip_path.write_text(json.dumps(payload), encoding="utf-8")
    reloaded = EngineAdapter.load(roundtrip_path)
    assert reloaded.binary_paths == adapter.binary_paths
    assert reloaded.build == adapter.build


def test_v03_build_defaults_fill_cwd_and_timeout(tmp_path: Path) -> None:
    adapter = _write_adapter(
        tmp_path,
        build={"argv": ["{python}", "-c", "pass"]},
    )

    assert adapter.build == {
        "argv": ["{python}", "-c", "pass"],
        "cwd": None,
        "timeout_s": 300.0,
    }
    assert adapter.to_dict()["build"] == {
        "argv": ["{python}", "-c", "pass"],
        "cwd": None,
        "timeout_s": 300.0,
    }


def test_v03_without_optional_fields_omits_them_from_to_dict(tmp_path: Path) -> None:
    adapter = _write_adapter(tmp_path)
    payload = adapter.to_dict()
    assert adapter.binary_paths == ()
    assert adapter.build is None
    assert "binary_paths" not in payload
    assert "build" not in payload


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"target_device": None}, "target_device"),
        ({"target_device": ""}, "target_device"),
        ({"include_capabilities": False}, "target_device"),
        (
            {"target_device": "xpu"},
            "included in capabilities.device_types",
        ),
        (
            {"capabilities": {"device_types": ["cpu"], "dtypes": ["float32"], "max_rank": -1}},
            "max_rank",
        ),
    ],
)
def test_v03_requires_v02_capability_validation(
    tmp_path: Path, kwargs: dict[str, Any], message: str
) -> None:
    document = _document(**kwargs)
    path = tmp_path / "adapter.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(AgentProtocolError, match=message):
        EngineAdapter.load(path)


def test_v03_requires_capabilities_object(tmp_path: Path) -> None:
    document = _document()
    document.pop("capabilities")
    path = tmp_path / "adapter.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(AgentProtocolError, match="capabilities"):
        EngineAdapter.load(path)


@pytest.mark.parametrize(
    "binary_paths",
    [
        [],
        [""],
        ["build/a.dll", "build/a.dll"],
        ["build/a.dll", 3],
        "build/a.dll",
        {"path": "build/a.dll"},
    ],
)
def test_binary_paths_validation_negatives(
    tmp_path: Path, binary_paths: Any
) -> None:
    document = _document(binary_paths=binary_paths)
    path = tmp_path / "adapter.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(AgentProtocolError, match="binary_paths"):
        EngineAdapter.load(path)


@pytest.mark.parametrize(
    ("build", "message"),
    [
        ("not-an-object", "build must be an object"),
        ({}, "argv is required"),
        ({"argv": []}, "non-empty string array"),
        ({"argv": ["{python}", ""]}, "non-empty string array"),
        ({"argv": ["{python}", 3]}, "non-empty string array"),
        ({"argv": ["{python}"], "unknown": True}, "unknown field"),
        ({"argv": ["{python}"], "cwd": 3}, "cwd must be a string or null"),
        ({"argv": ["{python}"], "cwd": ""}, "cwd must be a string or null"),
        ({"argv": ["{python}"], "cwd": "/absolute"}, "relative"),
        ({"argv": ["{python}"], "cwd": "C:\\absolute"}, "relative"),
        ({"argv": ["{python}"], "timeout_s": 0}, "positive finite"),
        ({"argv": ["{python}"], "timeout_s": -1}, "positive finite"),
        ({"argv": ["{python}"], "timeout_s": float("nan")}, "positive finite"),
        ({"argv": ["{python}"], "timeout_s": float("inf")}, "positive finite"),
        ({"argv": ["{python}"], "timeout_s": True}, "positive finite"),
        ({"argv": ["{python}"], "timeout_s": "300"}, "positive finite"),
    ],
)
def test_build_validation_negatives(
    tmp_path: Path, build: Any, message: str
) -> None:
    document = _document(build=build)
    path = tmp_path / "adapter.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(AgentProtocolError, match=message):
        EngineAdapter.load(path)


def test_build_argv_may_repeat_arguments(tmp_path: Path) -> None:
    adapter = _write_adapter(
        tmp_path,
        build={"argv": ["{python}", "-c", "pass", "-c"]},
    )
    assert adapter.build is not None
    assert adapter.build["argv"] == ["{python}", "-c", "pass", "-c"]


def test_build_placeholders_allow_only_python_and_adapter_dir(tmp_path: Path) -> None:
    adapter = _write_adapter(
        tmp_path,
        build={
            "argv": ["{python}", "-c", "print('{adapter_dir}')"],
            "cwd": "{adapter_dir}",
        },
    )
    assert adapter.build is not None

    for placeholder in ("{testcase}", "{output}", "{unknown}"):
        document = _document(
            build={"argv": ["{python}", "-c", "pass", placeholder]}
        )
        path = tmp_path / "bad-argv.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        with pytest.raises(AgentProtocolError, match="placeholder"):
            EngineAdapter.load(path)

        document = _document(build={"argv": ["{python}"], "cwd": placeholder})
        path = tmp_path / "bad-cwd.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        with pytest.raises(AgentProtocolError, match="placeholder"):
            EngineAdapter.load(path)


def test_legacy_v01_and_v02_adapters_remain_unchanged(tmp_path: Path) -> None:
    v01_path = tmp_path / "v01.json"
    v01_path.write_text(
        json.dumps(_document(format_version="0.1", include_capabilities=False)),
        encoding="utf-8",
    )
    v01 = EngineAdapter.load(v01_path)
    assert v01.format_version == "0.1"
    assert v01.target_device is None
    assert v01.capabilities is None
    assert v01.binary_paths == ()
    assert v01.build is None
    assert "binary_paths" not in v01.to_dict()
    assert "build" not in v01.to_dict()

    v02 = _write_adapter(tmp_path, name="v02.json", format_version="0.2")
    assert v02.format_version == "0.2"
    assert v02.target_device == "cpu"
    assert v02.capabilities is not None
    assert v02.binary_paths == ()
    assert v02.build is None
    assert "binary_paths" not in v02.to_dict()
    assert "build" not in v02.to_dict()

    normalized = normalize_adapter(v02.to_dict())
    assert "binary_paths" not in normalized
    assert "build" not in normalized
    assert normalized["format_version"] == "0.2"

    # v0.2 ignores v0.3-only fields instead of changing their legacy shape.
    v02_with_v03_fields = _write_adapter(
        tmp_path,
        name="v02-extra.json",
        format_version="0.2",
        binary_paths=["build/engine.dll"],
        build={"argv": ["{python}", "-c", "pass"]},
    )
    assert v02_with_v03_fields.binary_paths == ()
    assert v02_with_v03_fields.build is None
    assert "binary_paths" not in v02_with_v03_fields.to_dict()
    assert "build" not in v02_with_v03_fields.to_dict()

    v03 = _write_adapter(
        tmp_path,
        name="v03.json",
        binary_paths=["build/engine.dll"],
        build={"argv": ["{python}", "-c", "pass"]},
    )
    v03_normalized = normalize_adapter(v03.to_dict())
    assert v03_normalized["binary_paths"] == ["build/engine.dll"]
    assert v03_normalized["build"] == {
        "argv": ["{python}", "-c", "pass"],
        "cwd": None,
        "timeout_s": 300.0,
    }


def _binary_adapter(
    tmp_path: Path,
    *,
    root_name: str = "adapter",
    binary_paths: list[str] | None = None,
    files: dict[str, bytes] | None = None,
    cwd: str | None = None,
) -> EngineAdapter:
    root = tmp_path / root_name
    root.mkdir(parents=True, exist_ok=True)
    for relative, content in (files or {}).items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    return _write_adapter(
        root,
        binary_paths=binary_paths or ["build/engine.bin"],
        cwd=cwd,
    )


def test_binary_fingerprint_is_deterministic_and_sorted(tmp_path: Path) -> None:
    adapter = _binary_adapter(
        tmp_path,
        binary_paths=["build/lib.dll", "build/engine.bin"],
        files={"build/engine.bin": b"engine-v1", "build/lib.dll": b"lib-v1"},
    )
    expected_manifest = {
        "format": "inferref-binary-fingerprint/v1",
        "files": [
            {
                "path": "build/engine.bin",
                "sha256": sha256_file(tmp_path / "adapter" / "build" / "engine.bin"),
            },
            {
                "path": "build/lib.dll",
                "sha256": sha256_file(tmp_path / "adapter" / "build" / "lib.dll"),
            },
        ],
    }
    first = binary_paths_fingerprint(adapter)
    second = binary_paths_fingerprint(adapter)
    assert first == second
    assert first["fingerprint"] == canonical_json_sha256(expected_manifest)
    assert list(first["files"]) == ["build/engine.bin", "build/lib.dll"]
    assert first["files"]["build/engine.bin"] == sha256_file(
        tmp_path / "adapter" / "build" / "engine.bin"
    )

    reversed_adapter = _binary_adapter(
        tmp_path,
        root_name="adapter-reversed",
        binary_paths=["build/engine.bin", "build/lib.dll"],
        files={"build/engine.bin": b"engine-v1", "build/lib.dll": b"lib-v1"},
    )
    assert binary_paths_fingerprint(reversed_adapter)["fingerprint"] == first["fingerprint"]

    assert binary_paths_fingerprint(adapter.source)["fingerprint"] == first["fingerprint"]
    assert (
        binary_paths_fingerprint(adapter.to_dict())["fingerprint"]
        == first["fingerprint"]
    )

    (tmp_path / "adapter" / "build" / "engine.bin").write_bytes(b"engine-v2")
    changed = binary_paths_fingerprint(adapter)
    assert changed["fingerprint"] != first["fingerprint"]
    assert changed["files"]["build/engine.bin"] == sha256_file(
        tmp_path / "adapter" / "build" / "engine.bin"
    )
    assert changed["files"]["build/lib.dll"] == first["files"]["build/lib.dll"]


def test_binary_fingerprint_resolves_relative_to_working_directory(
    tmp_path: Path,
) -> None:
    adapter = _binary_adapter(
        tmp_path,
        binary_paths=["bin/engine.bin"],
        files={"work/bin/engine.bin": b"engine"},
        cwd="work",
    )
    fingerprint = binary_paths_fingerprint(adapter)
    assert fingerprint["files"] == {
        "bin/engine.bin": sha256_file(
            tmp_path / "adapter" / "work" / "bin" / "engine.bin"
        )
    }

    outside = tmp_path / "external.bin"
    outside.write_bytes(b"external")
    absolute_adapter = _binary_adapter(
        tmp_path,
        root_name="absolute",
        binary_paths=[str(outside)],
        files={},
    )
    absolute_fingerprint = binary_paths_fingerprint(absolute_adapter)
    assert absolute_fingerprint["files"] == {
        outside.resolve().as_posix(): sha256_file(outside)
    }


def test_binary_fingerprint_fails_closed_on_invalid_paths(tmp_path: Path) -> None:
    adapter_root = tmp_path / "adapter"
    (adapter_root / "build").mkdir(parents=True)
    (tmp_path / "outside.bin").write_bytes(b"outside")
    (adapter_root / "build" / "dir").mkdir()

    missing = _binary_adapter(
        tmp_path, root_name="missing", binary_paths=["build/missing.bin"]
    )
    with pytest.raises(HashingError, match="does not exist"):
        binary_paths_fingerprint(missing)

    directory = _binary_adapter(
        tmp_path, root_name="directory", binary_paths=["build/dir"]
    )
    (tmp_path / "directory" / "build" / "dir").mkdir(parents=True)
    with pytest.raises(HashingError, match="not a regular file"):
        binary_paths_fingerprint(directory)

    escaping = _binary_adapter(
        tmp_path, root_name="escaping", binary_paths=["../outside.bin"]
    )
    with pytest.raises(HashingError, match="escapes"):
        binary_paths_fingerprint(escaping)

    no_paths = _write_adapter(tmp_path / "no-paths")
    with pytest.raises(HashingError, match="non-empty unique string array"):
        binary_paths_fingerprint(no_paths)


def test_binary_fingerprint_rejects_symlink_files_and_parents(
    tmp_path: Path,
) -> None:
    root = tmp_path / "symlink-adapter"
    (root / "build").mkdir(parents=True)
    real = root / "build" / "real.bin"
    real.write_bytes(b"real")
    link = root / "build" / "link.bin"
    try:
        link.symlink_to(real)
    except OSError as exc:
        pytest.skip(f"file symlinks are unavailable: {exc}")
    adapter = _write_adapter(root, binary_paths=["build/link.bin"])
    with pytest.raises(HashingError, match="symlink"):
        binary_paths_fingerprint(adapter)

    real_dir = root / "real-dir"
    real_dir.mkdir()
    (real_dir / "engine.bin").write_bytes(b"engine")
    linked_dir = root / "linked-dir"
    try:
        linked_dir.symlink_to(real_dir, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"directory symlinks are unavailable: {exc}")
    parent_adapter = _write_adapter(
        root,
        name="parent-adapter.json",
        binary_paths=["linked-dir/engine.bin"],
    )
    with pytest.raises(HashingError, match="symlink"):
        binary_paths_fingerprint(parent_adapter)


def test_binary_fingerprint_never_launches_engine(tmp_path: Path) -> None:
    marker = tmp_path / "launched.txt"
    adapter = _binary_adapter(
        tmp_path,
        binary_paths=["build/engine.bin"],
        files={"build/engine.bin": b"engine"},
    )
    command = [
        "{python}",
        "-c",
        f"from pathlib import Path; Path({str(marker)!r}).write_text('x')",
        "{testcase}",
        "{output}",
    ]
    adapter = _write_adapter(
        tmp_path / "launch",
        binary_paths=["engine.bin"],
        command=command,
    )
    (tmp_path / "launch" / "engine.bin").write_bytes(b"engine")
    binary_paths_fingerprint(adapter)
    resolve_engine_identity(adapter)
    assert not marker.exists()


def test_resolve_engine_identity_binds_binary_fingerprint(tmp_path: Path) -> None:
    adapter = _binary_adapter(
        tmp_path,
        binary_paths=["build/engine.bin"],
        files={"build/engine.bin": b"engine-v1"},
    )
    fingerprint = binary_paths_fingerprint(adapter)

    identity = resolve_engine_identity(adapter)

    assert identity == {
        "kind": "binary",
        "revision": f"sha256:{fingerprint['fingerprint'][:16]}",
        "dirty": False,
        "path_sha256": fingerprint["fingerprint"],
        "files": fingerprint["files"],
    }
    assert _validate_engine_identity(identity) == identity

    (tmp_path / "adapter" / "build" / "engine.bin").write_bytes(b"engine-v2")
    changed_identity = resolve_engine_identity(adapter)
    assert changed_identity["kind"] == "binary"
    assert changed_identity["revision"] != identity["revision"]
    assert changed_identity["path_sha256"] == binary_paths_fingerprint(adapter)["fingerprint"]


def test_resolve_engine_identity_explicit_revision_for_legacy_adapter(
    tmp_path: Path,
) -> None:
    adapter = _write_adapter(tmp_path, format_version="0.2")
    identity = resolve_engine_identity(adapter, explicit_revision="rev-123")
    assert identity == {"kind": "manual", "revision": "rev-123", "dirty": False}


def test_resolve_engine_identity_fails_closed_on_missing_binary(tmp_path: Path) -> None:
    adapter = _write_adapter(tmp_path, binary_paths=["build/missing.bin"])
    with pytest.raises(HashingError, match="does not exist"):
        resolve_engine_identity(adapter)


def test_run_adapter_build_success_expands_placeholders_and_cwd(
    tmp_path: Path,
) -> None:
    build_dir = tmp_path / "build"
    build_dir.mkdir()
    adapter = _write_adapter(
        tmp_path,
        build={
            "argv": [
                "{python}",
                "-c",
                (
                    "import sys; from pathlib import Path; "
                    "Path('built.txt').write_text('ok'); "
                    "print('built'); sys.stderr.write('warn')"
                ),
            ],
            "cwd": "build",
            "timeout_s": 12.5,
        },
    )

    result = run_adapter_build(adapter)

    assert result["status"] == "ok"
    assert result["exit_code"] == 0
    assert result["error"] is None
    assert "built" in result["stdout"]
    assert "warn" in result["stderr"]
    assert result["argv"][0] == str(Path(sys.executable).absolute())
    assert all("{python}" not in item for item in result["argv"])
    assert result["cwd"] == str(build_dir.resolve())
    assert result["timeout_s"] == 12.5
    assert (build_dir / "built.txt").read_text(encoding="utf-8") == "ok"


def test_run_adapter_build_defaults_to_adapter_directory(tmp_path: Path) -> None:
    adapter = _write_adapter(
        tmp_path,
        cwd="engine-work",
        build={
            "argv": [
                "{python}",
                "-c",
                "from pathlib import Path; Path('built.txt').write_text('ok')",
            ]
        },
    )
    result = run_adapter_build(adapter)
    assert result["status"] == "ok"
    assert result["cwd"] == str(tmp_path.resolve())
    assert result["timeout_s"] == 300.0
    assert (tmp_path / "built.txt").is_file()
    assert not (tmp_path / "engine-work" / "built.txt").exists()


def test_run_adapter_build_failure_returns_bounded_diagnostics(
    tmp_path: Path,
) -> None:
    adapter = _write_adapter(
        tmp_path,
        max_output_chars=1024,
        build={
            "argv": [
                "{python}",
                "-c",
                (
                    "import sys; sys.stdout.write('O' * 5000); "
                    "sys.stderr.write('E' * 5000); raise SystemExit(7)"
                ),
            ]
        },
    )

    result = run_adapter_build(adapter)

    assert result["status"] == "failed"
    assert result["exit_code"] == 7
    assert len(result["stdout"]) <= 1024
    assert len(result["stderr"]) <= 1024
    assert "truncated" in result["stdout"]
    assert "truncated" in result["stderr"]
    assert result["stdout"].startswith("O")
    assert result["stderr"].startswith("E")
    assert "7" in result["error"]


def test_run_adapter_build_timeout_returns_structured_result(tmp_path: Path) -> None:
    adapter = _write_adapter(
        tmp_path,
        build={
            "argv": ["{python}", "-c", "import time; time.sleep(30)"],
            "timeout_s": 10,
        },
    )

    result = run_adapter_build(adapter, timeout_s=0.5)

    assert result["status"] == "timeout"
    assert result["exit_code"] is None
    assert result["timeout_s"] == 0.5
    assert "timed out" in result["error"]


def test_run_adapter_build_policy_rejects_cwd_before_launch(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    marker = outside / "ran.txt"
    adapter = _write_adapter(
        tmp_path,
        build={
            "argv": [
                "{python}",
                "-c",
                "from pathlib import Path; Path('ran.txt').write_text('x')",
            ],
            "cwd": "outside",
        },
    )
    policy = MCPPathPolicy.create(read_roots=[allowed], write_roots=[allowed])

    result = run_adapter_build(adapter, policy=policy)

    assert result["status"] == "error"
    assert "path policy" in result["error"]
    assert not marker.exists()

    callback_result = run_adapter_build(adapter, policy=policy.write)
    assert callback_result["status"] == "error"
    assert "path policy" in callback_result["error"]
    assert not marker.exists()


def test_run_adapter_build_policy_accepts_cwd_under_write_root(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    build_dir = workspace / "build"
    build_dir.mkdir(parents=True)
    adapter = _write_adapter(
        workspace,
        build={
            "argv": [
                "{python}",
                "-c",
                "from pathlib import Path; Path('built.txt').write_text('ok')",
            ],
            "cwd": "build",
        },
    )
    policy = MCPPathPolicy.create(read_roots=[workspace], write_roots=[workspace])

    result = run_adapter_build(adapter, policy=policy.write)

    assert result["status"] == "ok"
    assert (build_dir / "built.txt").is_file()


def test_run_adapter_build_missing_build_returns_error(tmp_path: Path) -> None:
    adapter = _write_adapter(tmp_path)
    result = run_adapter_build(adapter)
    assert result["status"] == "error"
    assert result["exit_code"] is None
    assert result["argv"] == []
    assert "does not declare a build" in result["error"]


def test_run_adapter_build_missing_cwd_returns_error_without_launch(
    tmp_path: Path,
) -> None:
    marker = tmp_path / "ran.txt"
    adapter = _write_adapter(
        tmp_path,
        build={
            "argv": [
                "{python}",
                "-c",
                "from pathlib import Path; Path('ran.txt').write_text('x')",
            ],
            "cwd": "missing",
        },
    )

    result = run_adapter_build(adapter)

    assert result["status"] == "error"
    assert "does not exist" in result["error"]
    assert not marker.exists()


def test_run_adapter_build_uses_shell_false_argv_array(tmp_path: Path) -> None:
    payload = "literal && echo injected > pwned.txt"
    adapter = _write_adapter(
        tmp_path,
        build={
            "argv": [
                "{python}",
                "-c",
                "import sys; print(sys.argv[1])",
                payload,
            ]
        },
    )

    result = run_adapter_build(adapter)

    assert result["status"] == "ok"
    assert result["argv"] == [
        str(Path(sys.executable).absolute()),
        "-c",
        "import sys; print(sys.argv[1])",
        payload,
    ]
    assert result["stdout"].strip() == payload
    assert not (tmp_path / "pwned.txt").exists()


def test_run_adapter_build_oserror_returns_structured_error(tmp_path: Path) -> None:
    adapter = _write_adapter(
        tmp_path,
        build={"argv": ["inferref-missing-build-tool-xyz"]},
    )
    result = run_adapter_build(adapter)
    assert result["status"] == "error"
    assert result["exit_code"] is None
    assert result["error"]


def test_run_adapter_build_rejects_invalid_timeout_override(tmp_path: Path) -> None:
    adapter = _write_adapter(
        tmp_path,
        build={"argv": ["{python}", "-c", "pass"]},
    )
    result = run_adapter_build(adapter, timeout_s=0)
    assert result["status"] == "error"
    assert "positive finite" in result["error"]


def test_build_is_opt_in_for_execute_adapter_and_run_engine(tmp_path: Path) -> None:
    testcase = _simple_testcase(tmp_path / "testcase")
    marker = tmp_path / "build-ran.txt"
    adapter = _write_adapter(
        tmp_path / "adapter-root",
        command=["{python}", "-c", COPY_ENGINE, "{testcase}", "{output}"],
        build={
            "argv": [
                "{python}",
                "-c",
                f"from pathlib import Path; Path({str(marker)!r}).write_text('x')",
            ]
        },
    )

    result = execute_adapter(testcase, adapter, tmp_path / "runs")
    assert result["status"] == "pass"
    assert not marker.exists()

    response = run_engine(testcase, adapter.source, tmp_path / "service-runs")
    assert response.status == "pass"
    assert not marker.exists()


def test_execute_adapter_rejects_invalid_binary_paths_before_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    testcase = _simple_testcase(tmp_path / "testcase")
    adapter = _write_adapter(
        tmp_path / "adapter-root",
        command=["{python}", "-c", COPY_ENGINE, "{testcase}", "{output}"],
        binary_paths=["build/missing.dll"],
    )
    monkeypatch.setattr(
        "inferref.agent.executor._run_command",
        lambda *a, **k: pytest.fail("invalid binary_paths must not launch"),
    )
    with pytest.raises(AgentProtocolError, match="invalid adapter binary_paths"):
        execute_adapter(testcase, adapter, tmp_path / "runs")
    response = run_engine(testcase, adapter.source, tmp_path / "service-runs")
    assert response.status == "error"


def test_build_cwd_parent_escape_is_rejected_at_load(tmp_path: Path) -> None:
    path = tmp_path / "adapter.json"
    path.write_text(
        json.dumps(_document(build={"argv": ["{python}"], "cwd": "../outside"})),
        encoding="utf-8",
    )
    with pytest.raises(AgentProtocolError, match="relative to the adapter directory"):
        EngineAdapter.load(path)


def test_normalize_adapter_raw_build_matches_loaded_adapter(tmp_path: Path) -> None:
    path = tmp_path / "adapter.json"
    raw = _document(build={"argv": ["{python}", "-c", "pass"]})
    path.write_text(json.dumps(raw), encoding="utf-8")
    loaded = EngineAdapter.load(path)
    assert normalize_adapter(raw)["build"] == normalize_adapter(loaded)["build"]
    assert normalize_adapter(raw)["build"] == {
        "argv": ["{python}", "-c", "pass"],
        "cwd": None,
        "timeout_s": 300.0,
    }


def test_binary_paths_fingerprint_caches_unchanged_and_invalidates_on_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from inferref.alignment import hashing

    hashing._BINARY_HASH_CACHE.clear()
    adapter_root = tmp_path / "adapter-root"
    binary = adapter_root / "build" / "engine.bin"
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_bytes(b"version-1-payload")
    adapter = _write_adapter(adapter_root, binary_paths=["build/engine.bin"])

    hash_calls = 0
    orig_sha256_file = hashing.sha256_file

    def counted_sha256_file(path: str | Path) -> str:
        nonlocal hash_calls
        hash_calls += 1
        return orig_sha256_file(path)

    monkeypatch.setattr(hashing, "sha256_file", counted_sha256_file)

    first = binary_paths_fingerprint(adapter)
    second = binary_paths_fingerprint(adapter)
    assert first == second
    assert hash_calls == 1

    # Modify file content on disk -> must invalidate cache and produce new digest.
    binary.write_bytes(b"version-2-payload-updated")
    third = binary_paths_fingerprint(adapter)
    assert third["fingerprint"] != first["fingerprint"]
    assert third["files"]["build/engine.bin"] == orig_sha256_file(binary)
    assert hash_calls == 2


def test_binary_paths_fingerprint_invalidates_same_size_same_mtime_rewrite(
    tmp_path: Path,
) -> None:
    from inferref.alignment import hashing

    hashing._BINARY_HASH_CACHE.clear()
    adapter_root = tmp_path / "adapter-root"
    binary = adapter_root / "build" / "engine.bin"
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_bytes(b"engine-v1")
    adapter = _write_adapter(adapter_root, binary_paths=["build/engine.bin"])

    first = binary_paths_fingerprint(adapter)
    stat = binary.stat()
    # Simulate Windows' coarse timestamp tick: same size and exact same mtime.
    binary.write_bytes(b"engine-v2")
    os.utime(binary, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    second = binary_paths_fingerprint(adapter)

    assert second["fingerprint"] != first["fingerprint"]
    assert second["files"]["build/engine.bin"] == sha256_file(binary)


def test_binary_paths_fingerprint_rejects_symlink_introduced_after_cache(
    tmp_path: Path,
) -> None:
    from inferref.alignment import hashing

    hashing._BINARY_HASH_CACHE.clear()
    adapter_root = tmp_path / "adapter-root"
    binary = adapter_root / "build" / "engine.bin"
    target = adapter_root / "build" / "real.bin"
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_bytes(b"regular-binary")
    target.write_bytes(b"real-binary")
    adapter = _write_adapter(adapter_root, binary_paths=["build/engine.bin"])

    cached = binary_paths_fingerprint(adapter)
    assert cached["files"]["build/engine.bin"] == sha256_file(binary)

    binary.unlink()
    try:
        binary.symlink_to(target)
    except OSError as exc:
        pytest.skip(f"symlink creation is unavailable: {exc}")

    with pytest.raises(HashingError, match="symlink"):
        binary_paths_fingerprint(adapter)

