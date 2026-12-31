"""Regression tests for scripts/build_release_assets.py (stdlib-only, no CMake required)."""
from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import pytest

from scripts import build_release_assets as builder

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_tar_gz(archive: Path, files: dict[str, bytes]) -> Path:
    with tarfile.open(archive, "w:gz") as tar:
        for name, content in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    return archive


def _make_fake_source(
    root: Path, version: str = "0.15.0", *, cmake_version: str | None = None
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "inferref"\nversion = "{version}"\n',
        encoding="utf-8",
    )
    (root / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
    (root / "cpp/include/inferref").mkdir(parents=True)
    cmake_ver = version if cmake_version is None else cmake_version
    (root / "cpp/CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.16)\n"
        f"project(inferref_cpp VERSION {cmake_ver} LANGUAGES CXX)\n",
        encoding="utf-8",
    )
    (root / "cpp/include/inferref/header.hpp").write_text(
        "#pragma once\n", encoding="utf-8"
    )
    (root / "cpp/examples").mkdir(parents=True)
    (root / "cpp/examples/example.cpp").write_text(
        "int main() { return 0; }\n", encoding="utf-8"
    )
    (root / "tests/fixtures/cpp_quantization_goldens").mkdir(parents=True)
    (root / "tests/fixtures/cpp_quantization_goldens/golden.json").write_text(
        "{}\n", encoding="utf-8"
    )
    (root / "skills/inferref/agents").mkdir(parents=True)
    (root / "skills/inferref/references").mkdir(parents=True)
    (root / "skills/inferref/SKILL.md").write_text("# InferRef\n", encoding="utf-8")
    (root / "skills/inferref/agents/openai.yaml").write_text(
        "name: inferref\n", encoding="utf-8"
    )
    (root / "skills/inferref/references/cli.md").write_text(
        "# CLI\n", encoding="utf-8"
    )
    # Include cache artifacts that must be excluded from tarballs.
    (root / "skills/inferref/__pycache__").mkdir(parents=True)
    (root / "skills/inferref/__pycache__/junk.pyc").write_bytes(b"\x00\x01")
    return root


def test_version_mismatch_rejected(tmp_path: Path) -> None:
    source = _make_fake_source(tmp_path / "src", version="0.15.0")
    output = tmp_path / "out"
    with pytest.raises(SystemExit, match="does not match pyproject"):
        builder.main(
            [
                "--source",
                str(source),
                "--output",
                str(output),
                "--version",
                "0.14.9",
            ]
        )


def test_cmake_version_mismatch_rejected(tmp_path: Path) -> None:
    source = _make_fake_source(
        tmp_path / "src", version="0.15.1", cmake_version="0.15.0"
    )
    output = tmp_path / "out"
    with pytest.raises(
        SystemExit, match=r"cpp/CMakeLists\.txt version '0\.15\.0' does not match pyproject '0\.15\.1'"
    ):
        builder.main(["--source", str(source), "--output", str(output)])

    (source / "cpp/CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.16)\nproject(inferref_cpp LANGUAGES CXX)\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="could not read project version"):
        builder.main(["--source", str(source), "--output", str(output)])

    mismatched_archive = _write_tar_gz(
        tmp_path / "inferref-cpp-0.15.1.tar.gz",
        {
            "inferref-cpp-0.15.1/README.md": b"# SDK\n",
            "inferref-cpp-0.15.1/LICENSE": b"Apache-2.0\n",
            "inferref-cpp-0.15.1/cpp/CMakeLists.txt": (
                b"project(inferref_cpp VERSION 0.15.0 LANGUAGES CXX)\n"
            ),
        },
    )
    with pytest.raises(
        ValueError,
        match=r"cpp/CMakeLists\.txt version '0\.15\.0' does not match expected '0\.15\.1'",
    ):
        builder.verify_cpp_archive(mismatched_archive, "0.15.1", run_cmake=False)


def test_missing_extra_artifact_rejected(tmp_path: Path) -> None:
    source = _make_fake_source(tmp_path / "src", version="0.15.0")
    output = tmp_path / "out"
    with pytest.raises(SystemExit, match="checksum artifact does not exist"):
        builder.main(
            [
                "--source",
                str(source),
                "--output",
                str(output),
                "--extra-artifact",
                str(tmp_path / "missing.whl"),
            ]
        )


def test_build_and_archive_member_lists_with_extra_artifacts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _make_fake_source(tmp_path / "src", version="0.15.0")
    output = tmp_path / "out"
    wheel = tmp_path / "inferref-0.15.0-py3-none-any.whl"
    sdist = tmp_path / "inferref-0.15.0.tar.gz"
    wheel.write_bytes(b"fake-wheel-payload")
    sdist.write_bytes(b"fake-sdist-payload")

    builder.main(
        [
            "--source",
            str(source),
            "--output",
            str(output),
            "--extra-artifact",
            str(wheel),
            "--extra-artifact",
            str(sdist),
        ]
    )

    report = json.loads(capsys.readouterr().out)
    assert report["version"] == "0.15.0"
    assert report["assets"] == [
        "inferref-cpp-0.15.0.tar.gz",
        "inferref-skill-0.15.0.tar.gz",
    ]
    assert report["verified"] is False

    cpp_archive = output / "inferref-cpp-0.15.0.tar.gz"
    skill_archive = output / "inferref-skill-0.15.0.tar.gz"
    checksum_file = output / "SHA256SUMS"

    with tarfile.open(cpp_archive, "r:gz") as tar:
        cpp_names = set(tar.getnames())
        readme_member = tar.extractfile("inferref-cpp-0.15.0/README.md")
        assert readme_member is not None
        readme_text = readme_member.read().decode("utf-8")
    assert {
        "inferref-cpp-0.15.0/README.md",
        "inferref-cpp-0.15.0/LICENSE",
        "inferref-cpp-0.15.0/cpp/CMakeLists.txt",
        "inferref-cpp-0.15.0/cpp/include/inferref/header.hpp",
        "inferref-cpp-0.15.0/cpp/examples/example.cpp",
        "inferref-cpp-0.15.0/tests/fixtures/cpp_quantization_goldens/golden.json",
    } <= cpp_names
    assert "cmake --install" in readme_text
    assert "find_package(inferref_cpp 0.15.0 CONFIG REQUIRED)" in readme_text
    assert "inferref::headers" in readme_text

    with tarfile.open(skill_archive, "r:gz") as tar:
        skill_names = set(tar.getnames())
    assert {
        "inferref/SKILL.md",
        "inferref/LICENSE",
        "inferref/agents/openai.yaml",
        "inferref/references/cli.md",
    } <= skill_names
    assert not any("__pycache__" in name or name.endswith(".pyc") for name in skill_names)

    builder.verify_release_assets(
        cpp_archive,
        skill_archive,
        checksum_file,
        "0.15.0",
        extra_artifacts=[wheel, sdist],
        run_cmake=False,
    )


def test_real_repo_archive_layout_and_verification(tmp_path: Path) -> None:
    version = builder.source_version(REPO_ROOT)
    output = tmp_path / "release-assets"
    builder.main(["--source", str(REPO_ROOT), "--output", str(output)])

    cpp_archive = output / f"inferref-cpp-{version}.tar.gz"
    skill_archive = output / f"inferref-skill-{version}.tar.gz"
    checksum_file = output / "SHA256SUMS"

    builder.verify_release_assets(
        cpp_archive,
        skill_archive,
        checksum_file,
        version,
        run_cmake=False,
    )


def test_verify_checksums_detects_tampered_digest_and_missing_entry(
    tmp_path: Path,
) -> None:
    artifact_a = tmp_path / "a.tar.gz"
    artifact_b = tmp_path / "b.whl"
    artifact_a.write_bytes(b"payload-a")
    artifact_b.write_bytes(b"payload-b")
    checksum_file = tmp_path / "SHA256SUMS"

    # Valid manifest passes.
    checksum_file.write_text(
        f"{builder._sha256(artifact_a)}  {artifact_a.name}\n"
        f"{builder._sha256(artifact_b)}  {artifact_b.name}\n",
        encoding="utf-8",
    )
    builder.verify_checksums(checksum_file, [artifact_a, artifact_b])

    # Tampered digest fails.
    checksum_file.write_text(
        f"{'0' * 64}  {artifact_a.name}\n"
        f"{builder._sha256(artifact_b)}  {artifact_b.name}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        builder.verify_checksums(checksum_file, [artifact_a, artifact_b])

    # Missing entry fails.
    checksum_file.write_text(
        f"{builder._sha256(artifact_a)}  {artifact_a.name}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="artifact missing from SHA256SUMS"):
        builder.verify_checksums(checksum_file, [artifact_a, artifact_b])

    # Malformed line fails.
    checksum_file.write_text("not-a-valid-line\n", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed SHA256SUMS line"):
        builder.verify_checksums(checksum_file, [artifact_a])

    # Duplicate entry fails.
    digest_a = builder._sha256(artifact_a)
    checksum_file.write_text(
        f"{digest_a}  {artifact_a.name}\n{digest_a}  {artifact_a.name}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate SHA256SUMS entry"):
        builder.verify_checksums(checksum_file, [artifact_a])


def test_verify_cpp_archive_runs_documented_cmake_commands_outside_repo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = _write_tar_gz(
        tmp_path / "inferref-cpp-0.15.0.tar.gz",
        {
            "inferref-cpp-0.15.0/README.md": b"# SDK\n",
            "inferref-cpp-0.15.0/LICENSE": b"Apache-2.0\n",
            "inferref-cpp-0.15.0/cpp/CMakeLists.txt": (
                b"project(inferref_cpp VERSION 0.15.0 LANGUAGES CXX)\n"
            ),
        },
    )
    recorded: list[tuple[list[str], Path]] = []
    consumer_cmake_seen: list[str] = []

    def fake_run(command: list[str], *, cwd: Path, check: bool) -> None:
        assert check is True
        assert not cwd.resolve().is_relative_to(REPO_ROOT)
        assert (cwd / "inferref-cpp-0.15.0/cpp/CMakeLists.txt").is_file()
        if not consumer_cmake_seen:
            consumer_cmake_seen.append(
                (cwd / "consumer/CMakeLists.txt").read_text(encoding="utf-8")
            )
            assert (cwd / "consumer/main.cpp").is_file()
        recorded.append((list(command), cwd))

    monkeypatch.setattr(builder.subprocess, "run", fake_run)
    builder.verify_cpp_archive(archive, "0.15.0", run_cmake=True)

    assert len(recorded) == 7
    verify_cwd = recorded[0][1]
    install_prefix = str((verify_cwd / "install").resolve())
    assert [cmd for cmd, _ in recorded] == [
        [
            "cmake",
            "-S",
            "inferref-cpp-0.15.0/cpp",
            "-B",
            "build",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DINFERREF_CPP_WERROR=ON",
        ],
        ["cmake", "--build", "build", "--config", "Release"],
        ["ctest", "--test-dir", "build", "-C", "Release", "--output-on-failure"],
        ["cmake", "--install", "build", "--config", "Release", "--prefix", "install"],
        [
            "cmake",
            "-S",
            "consumer",
            "-B",
            "consumer-build",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_PREFIX_PATH={install_prefix}",
        ],
        ["cmake", "--build", "consumer-build", "--config", "Release"],
        [
            "ctest",
            "--test-dir",
            "consumer-build",
            "-C",
            "Release",
            "--output-on-failure",
        ],
    ]
    assert "find_package(inferref_cpp 0.15.0 CONFIG REQUIRED)" in consumer_cmake_seen[0]
    assert "inferref::headers" in consumer_cmake_seen[0]


@pytest.mark.parametrize("omitted", ["README.md", "LICENSE", "cpp/CMakeLists.txt"])
def test_verify_cpp_archive_rejects_missing_required_file(
    tmp_path: Path, omitted: str
) -> None:
    files = {
        "inferref-cpp-0.15.0/README.md": b"# SDK\n",
        "inferref-cpp-0.15.0/LICENSE": b"Apache-2.0\n",
        "inferref-cpp-0.15.0/cpp/CMakeLists.txt": (
            b"project(inferref_cpp VERSION 0.15.0 LANGUAGES CXX)\n"
        ),
    }
    del files[f"inferref-cpp-0.15.0/{omitted}"]
    archive = _write_tar_gz(tmp_path / "inferref-cpp-0.15.0.tar.gz", files)

    with pytest.raises(ValueError, match="required C\\+\\+ archive file missing or empty"):
        builder.verify_cpp_archive(archive, "0.15.0", run_cmake=False)


@pytest.mark.parametrize(
    "omitted",
    [
        "inferref/SKILL.md",
        "inferref/LICENSE",
        "inferref/agents/openai.yaml",
    ],
)
def test_verify_skill_archive_rejects_missing_or_empty_required_file(
    tmp_path: Path, omitted: str
) -> None:
    base_files = {
        "inferref/SKILL.md": b"# Skill\n",
        "inferref/LICENSE": b"Apache-2.0\n",
        "inferref/agents/openai.yaml": b"name: inferref\n",
        "inferref/references/cli.md": b"# CLI\n",
    }

    missing_files = dict(base_files)
    del missing_files[omitted]
    missing_archive = _write_tar_gz(tmp_path / "missing.tar.gz", missing_files)
    with pytest.raises(ValueError, match="required skill archive file missing or empty"):
        builder.verify_skill_archive(missing_archive)

    empty_files = dict(base_files)
    empty_files[omitted] = b""
    empty_archive = _write_tar_gz(tmp_path / "empty.tar.gz", empty_files)
    with pytest.raises(ValueError, match="required skill archive file missing or empty"):
        builder.verify_skill_archive(empty_archive)


def test_verify_skill_archive_rejects_missing_or_empty_references_dir(
    tmp_path: Path,
) -> None:
    no_refs = _write_tar_gz(
        tmp_path / "no-refs.tar.gz",
        {
            "inferref/SKILL.md": b"# Skill\n",
            "inferref/LICENSE": b"Apache-2.0\n",
            "inferref/agents/openai.yaml": b"name: inferref\n",
        },
    )
    with pytest.raises(ValueError, match="required skill archive directory missing"):
        builder.verify_skill_archive(no_refs)

    empty_refs = _write_tar_gz(
        tmp_path / "empty-refs.tar.gz",
        {
            "inferref/SKILL.md": b"# Skill\n",
            "inferref/LICENSE": b"Apache-2.0\n",
            "inferref/agents/openai.yaml": b"name: inferref\n",
            "inferref/references/empty.md": b"",
        },
    )
    with pytest.raises(ValueError, match="required skill archive directory is empty"):
        builder.verify_skill_archive(empty_refs)


def test_cli_verify_flag_invokes_verification_and_reports_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _make_fake_source(tmp_path / "src", version="0.15.0")
    output = tmp_path / "out"
    called: list[bool] = []

    def fake_verify_cpp(archive: Path, version: str, *, run_cmake: bool = True) -> None:
        called.append(run_cmake)
        assert archive.is_file()
        assert version == "0.15.0"

    monkeypatch.setattr(builder, "verify_cpp_archive", fake_verify_cpp)
    builder.main(["--source", str(source), "--output", str(output), "--verify"])

    assert called == [True]
    report = json.loads(capsys.readouterr().out)
    assert report["verified"] is True

    def failing_verify_skill(archive: Path) -> None:
        raise ValueError("broken skill")

    monkeypatch.setattr(builder, "verify_skill_archive", failing_verify_skill)
    with pytest.raises(SystemExit, match="release asset verification failed: broken skill"):
        builder.main(["--source", str(source), "--output", str(output), "--verify"])
