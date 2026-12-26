"""Shared core-suite fixtures for CMake-driven C++ integration tests.

Deliberately free of any PyTorch import so ``tests/core/`` stays runnable in
framework-neutral environments without ``torch`` installed.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import NoReturn

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

_CPP_TARGETS = (
    "inferref_bridge",
    "inferref_bridge_selftest",
    "inferref_quantization_selftest",
)

# Markers that indicate CMake could not find a working C++ compiler during
# configure.  Include-file errors ("cannot open include file", "c1083",
# "no such file or directory") are deliberately excluded so broken #include
# directives fail tests instead of silently skipping.
_COMPILER_UNAVAILABLE_MARKERS = (
    "no cmake_cxx_compiler",
    "the c++ compiler",
    "is not able to compile a simple test program",
    "compiler not found",
)


def _require_cpp_tests() -> bool:
    return os.environ.get("INFERREF_REQUIRE_CPP_TESTS", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }


def _skip_or_fail_cpp(reason: str) -> NoReturn:
    if _require_cpp_tests():
        pytest.fail(f"{reason}\n(INFERREF_REQUIRE_CPP_TESTS is enabled)")
    pytest.skip(reason)


def compiler_unavailable(output: str) -> bool:
    """Return True only when CMake configure output indicates no C++ compiler."""
    lowered = output.lower()
    return any(marker in lowered for marker in _COMPILER_UNAVAILABLE_MARKERS)


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _locate_binary(build_dir: Path, name: str) -> Path | None:
    for candidate in (
        build_dir / f"{name}.exe",
        build_dir / name,
        build_dir / "Release" / f"{name}.exe",
        build_dir / "Release" / name,
        build_dir / "Debug" / f"{name}.exe",
        build_dir / "Debug" / name,
    ):
        if candidate.is_file():
            return candidate
    return None


def _locate_required_binaries(
    build_dir: Path, names: Sequence[str]
) -> dict[str, Path]:
    located: dict[str, Path] = {}
    missing: list[str] = []
    for name in names:
        binary = _locate_binary(build_dir, name)
        if binary is None:
            missing.append(name)
        else:
            located[name] = binary
    if missing:
        pytest.fail(
            f"Built C++ binary/binaries not found in {build_dir}: "
            + ", ".join(missing)
        )
    return located


def configure_and_build_cmake(
    source_dir: Path,
    build_dir: Path,
    *,
    configure_args: Sequence[str] = (),
    targets: Sequence[str] = (),
    config: str | None = None,
) -> Path:
    """Configure and build a CMake project.

    Skips (or fails when ``INFERREF_REQUIRE_CPP_TESTS=1``) only when CMake is
    absent or CMake configure fails because no C++ compiler is installed.  Any
    other configure error or any non-zero build exit code fails the test.
    """
    cmake = shutil.which("cmake")
    if not cmake:
        _skip_or_fail_cpp("CMake is not available on PATH")

    configure = _run(
        [cmake, "-S", str(source_dir), "-B", str(build_dir), *configure_args]
    )
    if configure.returncode != 0:
        combined = f"{configure.stdout}\n{configure.stderr}"
        if compiler_unavailable(combined):
            _skip_or_fail_cpp(
                f"No C++ compiler available for CMake:\n{combined}"
            )
        pytest.fail(
            f"CMake configure failed with returncode {configure.returncode}:\n"
            f"STDOUT:\n{configure.stdout}\nSTDERR:\n{configure.stderr}"
        )

    build_cmd = [cmake, "--build", str(build_dir)]
    if config:
        build_cmd.extend(["--config", config])
    if targets:
        build_cmd.extend(["--target", *targets])

    build = _run(build_cmd)
    if build.returncode != 0:
        pytest.fail(
            f"CMake build failed with returncode {build.returncode}:\n"
            f"STDOUT:\n{build.stdout}\nSTDERR:\n{build.stderr}"
        )
    return build_dir


@pytest.fixture(scope="session")
def cpp_build_binaries(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, Path]:
    """Build or reuse the InferRef C++ bridge and quantization binaries once per session."""
    env_build_dir = os.environ.get("INFERREF_CPP_BUILD_DIR", "").strip()
    if env_build_dir:
        build_dir = Path(env_build_dir)
        if not build_dir.is_absolute() and not build_dir.is_dir():
            build_dir = REPO_ROOT / build_dir
        if not build_dir.is_dir():
            pytest.fail(
                f"INFERREF_CPP_BUILD_DIR does not exist or is not a directory: "
                f"{build_dir}"
            )
        return _locate_required_binaries(build_dir, _CPP_TARGETS)

    build_dir = tmp_path_factory.mktemp("inferref-cpp-build")
    configure_and_build_cmake(
        REPO_ROOT / "cpp",
        build_dir,
        configure_args=("-DCMAKE_BUILD_TYPE=Release",),
        targets=_CPP_TARGETS,
        config="Release",
    )
    return _locate_required_binaries(build_dir, _CPP_TARGETS)


@pytest.fixture(scope="session")
def bridge_binaries(
    cpp_build_binaries: dict[str, Path],
) -> tuple[Path, Path]:
    """Return ``(inferref_bridge, inferref_bridge_selftest)`` from the shared build."""
    return (
        cpp_build_binaries["inferref_bridge"],
        cpp_build_binaries["inferref_bridge_selftest"],
    )


@pytest.fixture(scope="session")
def quantization_selftest_binary(request: pytest.FixtureRequest) -> Path:
    """Return ``inferref_quantization_selftest`` from override or the shared build."""
    override = os.environ.get("INFERREF_CPP_QUANTIZATION_SELFTEST", "").strip()
    if override:
        path = Path(override)
        if not path.is_file():
            pytest.fail(
                f"INFERREF_CPP_QUANTIZATION_SELFTEST does not exist: {path}"
            )
        return path
    binaries: dict[str, Path] = request.getfixturevalue("cpp_build_binaries")
    return binaries["inferref_quantization_selftest"]


@pytest.fixture
def cmake_build_project() -> Callable[..., Path]:
    """Expose the shared CMake configure-and-build helper for scaffold tests."""
    return configure_and_build_cmake
