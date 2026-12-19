"""Regression tests for the release artifact gate (stdlib-only archive checks)."""
from __future__ import annotations

import io
import re
import tarfile
import zipfile
from pathlib import Path

import pytest

from scripts.check_distributions import check


def _pair(root: Path, *, typed: bool = True, source: str = "0.10.1") -> None:
    files = {
        "inferref/ir/version.py": f"INFERREF_VERSION = {source!r}\n".encode(),
        "inferref/alignment/runner.py": b"",
        "inferref/cli/main.py": b"",
    }
    if typed:
        files["inferref/py.typed"] = b""
    metadata = b"Metadata-Version: 2.1\nName: inferref\nVersion: 0.10.1\n"
    with zipfile.ZipFile(root / "inferref-0.10.1-py3-none-any.whl", "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
        archive.writestr("inferref-0.10.1.dist-info/METADATA", metadata)
    with tarfile.open(root / "inferref-0.10.1.tar.gz", "w:gz") as archive:
        for name, content in {**files, "PKG-INFO": metadata, "README.md": b"",
                              "pyproject.toml": b""}.items():
            info = tarfile.TarInfo("inferref-0.10.1/" + name)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))


def test_distribution_pair_and_expected_tag(tmp_path: Path) -> None:
    _pair(tmp_path)
    assert check(tmp_path, "0.10.1")[2] == "0.10.1"
    with pytest.raises(ValueError, match="expected version"):
        check(tmp_path, "0.10.0")


def test_distribution_marker_required(tmp_path: Path) -> None:
    _pair(tmp_path, typed=False)
    with pytest.raises(KeyError, match="py.typed"):
        check(tmp_path)


def test_distribution_versions_must_agree(tmp_path: Path) -> None:
    _pair(tmp_path, source="0.9.2")
    with pytest.raises(ValueError, match="versions disagree"):
        check(tmp_path)


def test_distribution_output_directory_must_be_unambiguous(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        check(tmp_path)
    _pair(tmp_path)
    (tmp_path / "old.whl").touch()
    with pytest.raises(ValueError, match="exactly one"):
        check(tmp_path)


def _optional_extra_dependencies(name: str) -> list[str]:
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")
    match = re.search(
        rf'(?ms)^{re.escape(name)} = \[\n(.*?)^\]', text
    )
    assert match is not None, f"optional dependency extra {name!r} missing"
    return re.findall(r'"([^"]+)"', match.group(1))


def test_mlx_optional_dependency_platform_markers() -> None:
    mlx = _optional_extra_dependencies("mlx")
    assert any("sys_platform == 'darwin'" in dep and dep.startswith("mlx>") for dep in mlx)
    assert any("sys_platform == 'linux'" in dep and dep.startswith("mlx[cpu]>") for dep in mlx)
    assert any("sys_platform == 'win32'" in dep and dep.startswith("mlx>") for dep in mlx)
    assert any("sys_platform == 'win32'" in dep and dep.startswith("mlx-cpu>") for dep in mlx)

    mlx_lm = _optional_extra_dependencies("mlx-lm")
    assert len(mlx_lm) == 2, mlx_lm
    assert any("sys_platform == 'darwin'" in dep and dep.startswith("mlx-lm>") for dep in mlx_lm)
    assert any("sys_platform == 'linux'" in dep and dep.startswith("mlx-lm[cpu]>") for dep in mlx_lm)
    assert not any("win32" in dep for dep in mlx_lm), mlx_lm
