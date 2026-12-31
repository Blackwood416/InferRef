"""Build the non-Python GitHub Release assets for InferRef.

The PyPI distribution contains the Python package, CLI and MCP entry points.
The C++ header-only SDK and the Agent skill are separate release assets so
``pip install inferref`` stays small and does not pretend to install C++.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import re
import subprocess
import tarfile
import tempfile
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path

PACKAGE_VERSION_RE = re.compile(r'^version\s*=\s*"([^"]+)"', re.MULTILINE)
CMAKE_VERSION_RE = re.compile(
    r"project\s*\(\s*inferref_cpp\b[^)]*\bVERSION\s+([^\s)]+)",
    re.DOTALL,
)
SHA256_LINE_RE = re.compile(r"^([0-9a-f]{64})  (.+)$")
SKIP_DIRECTORY_NAMES = {"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
SKIP_SUFFIXES = {".pyc", ".pyo"}
CPP_REQUIRED_FILES = ("README.md", "LICENSE", "cpp/CMakeLists.txt")
SKILL_REQUIRED_FILES = (
    "inferref/SKILL.md",
    "inferref/LICENSE",
    "inferref/agents/openai.yaml",
)
SKILL_REQUIRED_DIR = "inferref/references"


def source_version(root: Path) -> str:
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    match = PACKAGE_VERSION_RE.search(text)
    if not match:
        raise SystemExit("could not read project version from pyproject.toml")
    return match.group(1)


def cmake_version(cmake_lists: Path) -> str:
    text = cmake_lists.read_text(encoding="utf-8")
    match = CMAKE_VERSION_RE.search(text)
    if not match:
        raise ValueError(f"could not read project version from {cmake_lists}")
    return match.group(1)


def _add_file(tar: tarfile.TarFile, source: Path, arcname: str) -> None:
    info = tar.gettarinfo(str(source), arcname)
    info.uid = info.gid = 0
    info.uname = info.gname = "root"
    info.mtime = 0
    info.mode = 0o755 if source.stat().st_mode & 0o111 else 0o644
    with source.open("rb") as handle:
        tar.addfile(info, handle)


def _add_bytes(
    tar: tarfile.TarFile, data: bytes, arcname: str, mode: int = 0o644
) -> None:
    info = tarfile.TarInfo(arcname)
    info.size = len(data)
    info.uid = info.gid = 0
    info.uname = info.gname = "root"
    info.mtime = 0
    info.mode = mode
    tar.addfile(info, fileobj=io.BytesIO(data))


def _add_tree(tar: tarfile.TarFile, source: Path, arcname: str) -> None:
    info = tar.gettarinfo(str(source), arcname + "/")
    info.uid = info.gid = 0
    info.uname = info.gname = "root"
    info.mtime = 0
    info.mode = 0o755
    tar.addfile(info)
    for child in sorted(source.iterdir(), key=lambda item: item.name):
        if child.name in SKIP_DIRECTORY_NAMES or child.suffix in SKIP_SUFFIXES:
            continue
        child_arcname = f"{arcname}/{child.name}"
        if child.is_dir():
            _add_tree(tar, child, child_arcname)
        elif child.is_file():
            _add_file(tar, child, child_arcname)


@contextmanager
def _open_archive(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with (
        path.open("wb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar,
    ):
        yield tar


def _build_cpp(root: Path, version: str, output: Path) -> Path:
    asset = output / f"inferref-cpp-{version}.tar.gz"
    readme = (
        f"# InferRef C++ SDK {version}\n\n"
        "Header-only C++17 readers and comparators for InferRef artifacts.\n\n"
        "Build the bundled examples and self-tests with:\n\n"
        "```bash\n"
        f"cmake -S inferref-cpp-{version}/cpp -B build\n"
        "cmake --build build --config Release\n"
        "ctest --test-dir build -C Release --output-on-failure\n"
        "```\n\n"
        "Install the headers and CMake package into a prefix with:\n\n"
        "```bash\n"
        "cmake --install build --prefix /path/to/prefix\n"
        "```\n\n"
        "Then consume the installed package from another CMake project:\n\n"
        "```cmake\n"
        f"find_package(inferref_cpp {version} CONFIG REQUIRED)\n"
        "target_link_libraries(my_target PRIVATE inferref::headers)\n"
        "```\n\n"
        "The public headers are under `cpp/include/inferref/`; the CMake target\n"
        "`inferref::headers` (exported from `inferref_headers`) exposes them as an\n"
        "INTERFACE library. The committed `tests/fixtures/cpp_quantization_goldens/`\n"
        "files are included so the quantization and bridge self-tests remain runnable\n"
        "from this archive.\n"
    ).encode()
    with _open_archive(asset) as tar:
        tar_root = f"inferref-cpp-{version}"
        _add_bytes(tar, readme, f"{tar_root}/README.md")
        _add_file(tar, root / "LICENSE", f"{tar_root}/LICENSE")
        _add_file(tar, root / "cpp/CMakeLists.txt", f"{tar_root}/cpp/CMakeLists.txt")
        _add_tree(tar, root / "cpp/include", f"{tar_root}/cpp/include")
        _add_tree(tar, root / "cpp/examples", f"{tar_root}/cpp/examples")
        _add_tree(
            tar,
            root / "tests/fixtures/cpp_quantization_goldens",
            f"{tar_root}/tests/fixtures/cpp_quantization_goldens",
        )
    return asset


def _build_skill(root: Path, version: str, output: Path) -> Path:
    asset = output / f"inferref-skill-{version}.tar.gz"
    with _open_archive(asset) as tar:
        _add_tree(tar, root / "skills/inferref", "inferref")
        _add_file(tar, root / "LICENSE", "inferref/LICENSE")
    return asset


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_archive(archive: Path, destination: Path) -> None:
    if not archive.is_file():
        raise ValueError(f"release archive does not exist: {archive}")
    dest_root = destination.resolve()
    with tarfile.open(archive, "r:gz") as tar:
        if hasattr(tarfile, "data_filter"):
            tar.extractall(dest_root, filter="data")
        else:
            for member in tar.getmembers():
                target = (dest_root / member.name).resolve()
                if not target.is_relative_to(dest_root):
                    raise ValueError(
                        f"archive member escapes extraction directory: {member.name!r}"
                    )
            tar.extractall(dest_root)


def verify_checksums(
    checksum_file: Path, expected_artifacts: Sequence[Path]
) -> None:
    """Verify SHA256SUMS covers every expected artifact with a matching digest."""
    if not checksum_file.is_file():
        raise ValueError(f"checksum manifest does not exist: {checksum_file}")
    entries: dict[str, str] = {}
    for line_no, raw_line in enumerate(
        checksum_file.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not raw_line:
            continue
        match = SHA256_LINE_RE.match(raw_line)
        if not match:
            raise ValueError(
                f"malformed SHA256SUMS line {line_no}: {raw_line!r}"
            )
        digest, filename = match.groups()
        if filename in entries:
            raise ValueError(f"duplicate SHA256SUMS entry: {filename!r}")
        entries[filename] = digest
    if not entries:
        raise ValueError(f"checksum manifest is empty: {checksum_file}")
    for artifact in expected_artifacts:
        if not artifact.is_file():
            raise ValueError(f"expected artifact does not exist: {artifact}")
        expected_digest = entries.get(artifact.name)
        if expected_digest is None:
            raise ValueError(
                f"artifact missing from SHA256SUMS: {artifact.name}"
            )
        actual_digest = _sha256(artifact)
        if actual_digest != expected_digest:
            raise ValueError(
                f"SHA-256 mismatch for {artifact.name}: "
                f"manifest has {expected_digest}, actual is {actual_digest}"
            )


def verify_cpp_archive(
    archive: Path, version: str, *, run_cmake: bool = True
) -> None:
    """Extract the C++ SDK tarball outside the checkout and verify layout/tests."""
    tar_root = f"inferref-cpp-{version}"
    with tempfile.TemporaryDirectory(prefix="inferref-cpp-verify-") as temporary:
        tmp_dir = Path(temporary)
        _extract_archive(archive, tmp_dir)
        extracted = tmp_dir / tar_root
        if not extracted.is_dir():
            raise ValueError(
                f"expected top-level directory {tar_root!r} missing from {archive.name}"
            )
        for rel_path in CPP_REQUIRED_FILES:
            candidate = extracted / rel_path
            if not candidate.is_file() or candidate.stat().st_size == 0:
                raise ValueError(
                    f"required C++ archive file missing or empty: {tar_root}/{rel_path}"
                )
        actual_cmake_version = cmake_version(extracted / "cpp/CMakeLists.txt")
        if actual_cmake_version != version:
            raise ValueError(
                f"cpp/CMakeLists.txt version {actual_cmake_version!r} "
                f"does not match expected {version!r}"
            )
        if run_cmake:
            consumer_dir = tmp_dir / "consumer"
            consumer_dir.mkdir()
            (consumer_dir / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.16)\n"
                "project(inferref_consumer LANGUAGES CXX)\n"
                f"find_package(inferref_cpp {version} CONFIG REQUIRED)\n"
                "add_executable(consumer main.cpp)\n"
                "target_link_libraries(consumer PRIVATE inferref::headers)\n"
                "enable_testing()\n"
                "add_test(NAME consumer_smoke COMMAND consumer)\n",
                encoding="utf-8",
            )
            (consumer_dir / "main.cpp").write_text(
                '#include "inferref/bridge.hpp"\n'
                '#include "inferref/compare.hpp"\n'
                '#include "inferref/irtensor.hpp"\n'
                '#include "inferref/json.hpp"\n'
                '#include "inferref/kv_contract.hpp"\n'
                '#include "inferref/quantization.hpp"\n'
                '#include "inferref/testcase.hpp"\n'
                "\n"
                "int main() {\n"
                "    inferref::IRTensor tensor{};\n"
                "    return tensor.dtype == inferref::DataType::kInvalid ? 0 : 1;\n"
                "}\n",
                encoding="utf-8",
            )
            install_prefix = str((tmp_dir / "install").resolve())
            commands = (
                [
                    "cmake",
                    "-S",
                    f"{tar_root}/cpp",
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
            )
            for command in commands:
                subprocess.run(command, cwd=tmp_dir, check=True)


def verify_skill_archive(archive: Path) -> None:
    """Extract the Agent skill tarball and verify required files and references."""
    with tempfile.TemporaryDirectory(prefix="inferref-skill-verify-") as temporary:
        tmp_dir = Path(temporary)
        _extract_archive(archive, tmp_dir)
        for rel_path in SKILL_REQUIRED_FILES:
            candidate = tmp_dir / rel_path
            if not candidate.is_file() or candidate.stat().st_size == 0:
                raise ValueError(
                    f"required skill archive file missing or empty: {rel_path}"
                )
        refs_dir = tmp_dir / SKILL_REQUIRED_DIR
        if not refs_dir.is_dir():
            raise ValueError(
                f"required skill archive directory missing: {SKILL_REQUIRED_DIR}"
            )
        if not any(
            item.is_file() and item.stat().st_size > 0
            for item in refs_dir.rglob("*")
        ):
            raise ValueError(
                f"required skill archive directory is empty: {SKILL_REQUIRED_DIR}"
            )


def verify_release_assets(
    cpp_archive: Path,
    skill_archive: Path,
    checksum_file: Path,
    version: str,
    *,
    extra_artifacts: Sequence[Path] = (),
    run_cmake: bool = True,
) -> None:
    """Run all release asset verification checks."""
    verify_checksums(checksum_file, [cpp_archive, skill_archive, *extra_artifacts])
    verify_cpp_archive(cpp_archive, version, run_cmake=run_cmake)
    verify_skill_archive(skill_archive)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path(".scratch/release-assets"))
    parser.add_argument("--version")
    parser.add_argument(
        "--extra-artifact",
        action="append",
        type=Path,
        default=[],
        help="additional artifact to include in SHA256SUMS (repeatable or glob-expanded)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="verify SHA256SUMS, C++ SDK build/CTest, and skill archive after building",
    )
    args = parser.parse_args(argv)

    root = args.source.resolve()
    version = args.version or source_version(root)
    expected = source_version(root)
    if version != expected:
        raise SystemExit(
            f"release asset version {version!r} does not match pyproject {expected!r}"
        )
    try:
        cpp_version = cmake_version(root / "cpp/CMakeLists.txt")
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    if cpp_version != expected:
        raise SystemExit(
            f"cpp/CMakeLists.txt version {cpp_version!r} does not match pyproject {expected!r}"
        )
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    cpp_asset = _build_cpp(root, version, output)
    skill_asset = _build_skill(root, version, output)
    assets = [cpp_asset, skill_asset]
    extra_artifacts = [path.resolve() for path in args.extra_artifact]
    checksum_assets = [*assets, *extra_artifacts]
    checksum_lines = []
    for path in checksum_assets:
        if not path.is_file():
            raise SystemExit(f"checksum artifact does not exist: {path}")
        checksum_lines.append(f"{_sha256(path)}  {path.name}")
    checksum_file = output / "SHA256SUMS"
    checksum_file.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

    if args.verify:
        try:
            verify_release_assets(
                cpp_asset,
                skill_asset,
                checksum_file,
                version,
                extra_artifacts=extra_artifacts,
            )
        except (ValueError, subprocess.CalledProcessError, OSError) as exc:
            raise SystemExit(f"release asset verification failed: {exc}") from exc

    print(
        json.dumps(
            {
                "version": version,
                "assets": [str(path.name) for path in assets],
                "checksums": str(checksum_file),
                "verified": args.verify,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
