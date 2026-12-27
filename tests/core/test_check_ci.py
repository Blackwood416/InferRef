"""Unit tests for .circleci/check_ci.py JUnit XML skip-budget guards."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECK_CI = REPO_ROOT / ".circleci" / "check_ci.py"


def _write_junit(
    path: Path,
    *,
    passed: int = 0,
    skipped: int = 0,
    failed: int = 0,
    errored: int = 0,
) -> Path:
    lines = ['<?xml version="1.0" encoding="utf-8"?>', '<testsuite name="pytest">']
    for idx in range(passed):
        lines.append(f'  <testcase classname="suite.mod" name="test_pass_{idx}" />')
    for idx in range(skipped):
        lines.append(
            f'  <testcase classname="suite.mod" name="test_skip_{idx}">'
            '<skipped message="optional" /></testcase>'
        )
    for idx in range(failed):
        lines.append(
            f'  <testcase classname="suite.mod" name="test_fail_{idx}">'
            '<failure message="boom" /></testcase>'
        )
    for idx in range(errored):
        lines.append(
            f'  <testcase classname="suite.mod" name="test_err_{idx}">'
            '<error message="crash" /></testcase>'
        )
    lines.append("</testsuite>")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _run_check_ci(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(CHECK_CI), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_junit_results_passes_within_budget(tmp_path: Path) -> None:
    report = _write_junit(tmp_path / "results.xml", passed=10, skipped=2)
    res = _run_check_ci(
        "junit-results",
        str(report),
        "--min-tests",
        "10",
        "--max-skips",
        "2",
        "--label",
        "core-linux",
    )
    assert res.returncode == 0, res.stderr
    assert "core-linux: 10 test(s) executed successfully, 2 skipped" in res.stdout


def test_junit_results_fails_on_failure(tmp_path: Path) -> None:
    report = _write_junit(tmp_path / "results.xml", passed=10, failed=1)
    res = _run_check_ci(
        "junit-results",
        str(report),
        "--min-tests",
        "5",
        "--max-skips",
        "2",
    )
    assert res.returncode != 0
    assert "1 failure(s)" in res.stderr
    assert "suite.mod::test_fail_0" in res.stderr


def test_junit_results_fails_on_error(tmp_path: Path) -> None:
    report = _write_junit(tmp_path / "results.xml", passed=10, errored=1)
    res = _run_check_ci(
        "junit-results",
        str(report),
        "--min-tests",
        "5",
        "--max-skips",
        "2",
    )
    assert res.returncode != 0
    assert "1 error(s)" in res.stderr
    assert "suite.mod::test_err_0" in res.stderr


def test_junit_results_fails_below_min_tests(tmp_path: Path) -> None:
    report = _write_junit(tmp_path / "results.xml", passed=7, skipped=2)
    res = _run_check_ci(
        "junit-results",
        str(report),
        "--min-tests",
        "8",
        "--max-skips",
        "5",
    )
    assert res.returncode != 0
    assert "only 7 test(s) executed" in res.stderr
    assert "minimum required: 8" in res.stderr


def test_junit_results_fails_above_max_skips(tmp_path: Path) -> None:
    report = _write_junit(tmp_path / "results.xml", passed=10, skipped=3)
    res = _run_check_ci(
        "junit-results",
        str(report),
        "--min-tests",
        "5",
        "--max-skips",
        "2",
    )
    assert res.returncode != 0
    assert "3 test(s) skipped" in res.stderr
    assert "maximum allowed: 2" in res.stderr
    assert "suite.mod::test_skip_0" in res.stderr


def test_junit_results_fails_on_missing_report(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.xml"
    res = _run_check_ci(
        "junit-results",
        str(missing),
        "--min-tests",
        "1",
        "--max-skips",
        "0",
    )
    assert res.returncode != 0
    assert "failed to read JUnit XML report" in res.stderr


def test_bnb_results_preserves_zero_skip_and_min_eight_behavior(tmp_path: Path) -> None:
    good = _write_junit(tmp_path / "good.xml", passed=8, skipped=0)
    res_good = _run_check_ci("bnb-results", str(good))
    assert res_good.returncode == 0, res_good.stderr
    assert "bitsandbytes: 8 test(s) executed successfully, 0 skipped" in res_good.stdout

    too_few = _write_junit(tmp_path / "few.xml", passed=7, skipped=0)
    assert _run_check_ci("bnb-results", str(too_few)).returncode != 0

    with_skip = _write_junit(tmp_path / "skip.xml", passed=8, skipped=1)
    assert _run_check_ci("bnb-results", str(with_skip)).returncode != 0


def _write_mypy_fixture(
    root: Path,
    *,
    modules: dict[str, str],
    suppressed: list[str],
) -> Path:
    pkg = root / "samplepkg"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    for mod_name, source in modules.items():
        (pkg / f"{mod_name}.py").write_text(source, encoding="utf-8")
    suppressed_toml = ", ".join(f'"samplepkg.{m}"' for m in suppressed)
    pyproject = root / "pyproject.toml"
    pyproject.write_text(
        "[tool.mypy]\n"
        'python_version = "3.10"\n'
        "ignore_missing_imports = true\n\n"
        "[[tool.mypy.overrides]]\n"
        f"module = [{suppressed_toml}]\n"
        "ignore_errors = true\n",
        encoding="utf-8",
    )
    return pyproject


def test_mypy_ratchet_passes_when_within_ceiling_and_non_stale(tmp_path: Path) -> None:
    pyproject = _write_mypy_fixture(
        tmp_path,
        modules={"broken": "x: int = 'not-an-int'\n"},
        suppressed=["broken"],
    )
    res = _run_check_ci(
        "mypy-ratchet",
        "--pyproject",
        str(pyproject),
        "--max-suppressed",
        "1",
        "--target",
        "samplepkg",
    )
    assert res.returncode == 0, res.stderr
    assert "1 suppressed module(s) (ceiling=1), 0 stale" in res.stdout


def test_mypy_ratchet_fails_when_ceiling_exceeded(tmp_path: Path) -> None:
    pyproject = _write_mypy_fixture(
        tmp_path,
        modules={
            "broken_a": "x: int = 'a'\n",
            "broken_b": "y: int = 'b'\n",
        },
        suppressed=["broken_a", "broken_b"],
    )
    res = _run_check_ci(
        "mypy-ratchet",
        "--pyproject",
        str(pyproject),
        "--max-suppressed",
        "1",
        "--target",
        "samplepkg",
    )
    assert res.returncode != 0
    assert "exceeding ceiling of 1" in res.stderr


def test_mypy_ratchet_fails_on_stale_clean_module(tmp_path: Path) -> None:
    pyproject = _write_mypy_fixture(
        tmp_path,
        modules={
            "broken": "x: int = 'a'\n",
            "clean": "x: int = 1\n",
        },
        suppressed=["broken", "clean"],
    )
    res = _run_check_ci(
        "mypy-ratchet",
        "--pyproject",
        str(pyproject),
        "--max-suppressed",
        "2",
        "--target",
        "samplepkg",
    )
    assert res.returncode != 0
    assert "already pass mypy with 0 errors" in res.stderr
    assert "samplepkg.clean" in res.stderr

