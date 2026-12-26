"""Quantized dispatch through the C++ runtime bridge (InferRef 0.12 section 5.4).

The legacy two-argument ``DebugInvoke`` path must refuse a testcase 0.4 with
quantized inputs with ``kBridgeUnsupportedQuantization`` (exit code 4) instead
of silently dropping scales, and the Testcase-aware path must handle the same
fixture.  These tests build the reference bridge binaries with CMake and skip
only when no C++ toolchain is available.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpp

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_ROOT = REPO_ROOT / "tests" / "fixtures" / "cpp_quantization_goldens"
QUANTIZED_CASE = FIXTURE_ROOT / "cases" / "int8-per-group"


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def test_legacy_bridge_refuses_quantized_testcase(
    bridge_binaries: tuple[Path, Path], tmp_path: Path
) -> None:
    bridge, _ = bridge_binaries
    assert QUANTIZED_CASE.is_dir(), f"missing fixture: {QUANTIZED_CASE}"
    output_dir = tmp_path / "output"

    result = _run(
        [
            str(bridge),
            "--testcase",
            str(QUANTIZED_CASE),
            "--output",
            str(output_dir),
        ]
    )

    assert result.returncode == 4, (
        f"expected kBridgeUnsupportedQuantization (4), got {result.returncode}\n"
        f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )
    diagnostic = f"{result.stdout}\n{result.stderr}".lower()
    assert "unsupported_quantization" in diagnostic
    assert "quantizes input role(s) 'weight'" in diagnostic
    assert "debuginvokeex" in diagnostic
    assert not (output_dir / "manifest.json").exists()


def test_bridge_selftest_covers_quantized_and_unquantized_dispatch(
    bridge_binaries: tuple[Path, Path]
) -> None:
    _, selftest = bridge_binaries
    result = _run([str(selftest), str(FIXTURE_ROOT)])

    assert result.returncode == 0, (
        f"bridge self-test failed with {result.returncode}\n"
        f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )
    assert "kBridgeUnsupportedQuantization" in result.stdout
    assert "quantized 0.4 dispatch" in result.stdout
