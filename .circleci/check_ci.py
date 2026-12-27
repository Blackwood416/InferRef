"""Small CI-only assertions shared by CircleCI Linux and Windows jobs.

Keeping Python snippets in a real file avoids CircleCI 2.1 interpreting shell
heredoc ``<<`` tokens as configuration parameter interpolation.
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


def assert_no_torch(message: str) -> None:
    if importlib.util.find_spec("torch") is not None:
        raise SystemExit(message)
    print("confirmed: torch is not installed")


def check_frontend(hf_suite: str) -> None:
    import numpy
    import torch

    print(f"python {sys.version.split()[0]}")
    print(f"torch  {torch.__version__}")
    print(f"numpy  {numpy.__version__}")

    try:
        import transformers
    except ImportError:
        transformers = None
        print("transformers not installed (real-model tests will skip)")
    else:
        print(f"transformers {transformers.__version__}")

    if hf_suite.startswith("generic-"):
        if transformers is None:
            raise SystemExit("generic HF suite requested but transformers is absent")
        from transformers import LlamaConfig, LlamaForCausalLM  # noqa: F401

        print("generic Llama model APIs are available")
    elif hf_suite.startswith("qwen35-"):
        if transformers is None:
            raise SystemExit("Qwen3.5 suite requested but transformers is absent")
        required = (
            "Qwen3_5TextConfig",
            "Qwen3_5ForCausalLM",
            "Qwen3_5ForConditionalGeneration",
        )
        missing = [name for name in required if not hasattr(transformers, name)]
        if missing:
            raise SystemExit("Qwen3.5 capability missing: " + ", ".join(missing))
        print("Qwen3.5 model classes are available")
    elif hf_suite:
        raise SystemExit(f"unknown HF suite: {hf_suite}")

    missing_api: list[str] = []
    try:
        from torch.utils._python_dispatch import TorchDispatchMode  # noqa: F401
    except Exception as exc:  # pragma: no cover - CI diagnostic
        missing_api.append(f"TorchDispatchMode: {exc}")
    try:
        from torch.multiprocessing.reductions import StorageWeakRef  # noqa: F401
    except Exception as exc:  # pragma: no cover - CI diagnostic
        missing_api.append(f"StorageWeakRef: {exc}")

    import torch.nn.modules.module as module_api

    for hook in ("register_module_forward_pre_hook", "register_module_forward_hook"):
        if not hasattr(module_api, hook):
            missing_api.append(f"nn.modules.module.{hook}")

    if missing_api:
        raise SystemExit("private APIs unavailable:\n  " + "\n  ".join(missing_api))
    print("all required PyTorch APIs are present")


def verify_junit_results(
    report: str,
    *,
    min_tests: int,
    max_skips: int,
    label: str = "",
) -> None:
    prefix = label or "junit"
    if min_tests < 0:
        raise SystemExit(f"{prefix}: --min-tests must be non-negative, got {min_tests}")
    if max_skips < 0:
        raise SystemExit(f"{prefix}: --max-skips must be non-negative, got {max_skips}")

    try:
        root = ET.parse(report).getroot()
    except (OSError, ET.ParseError) as exc:
        raise SystemExit(f"{prefix}: failed to read JUnit XML report {report!r}: {exc}") from exc

    cases = root.findall(".//testcase")
    failures = [c for c in cases if c.find("failure") is not None]
    errors = [c for c in cases if c.find("error") is not None]
    skipped = [c for c in cases if c.find("skipped") is not None]

    total = len(cases)
    executed = total - len(skipped) - len(failures) - len(errors)

    def _case_name(case: ET.Element) -> str:
        classname = case.attrib.get("classname", "")
        name = case.attrib.get("name", "<unknown>")
        return f"{classname}::{name}" if classname else name

    if failures or errors:
        bad_names = [_case_name(c) for c in (failures + errors)[:5]]
        raise SystemExit(
            f"{prefix}: JUnit report {report} contains {len(failures)} failure(s) "
            f"and {len(errors)} error(s) (total={total}, executed={executed}, "
            f"skipped={len(skipped)}): {', '.join(bad_names)}"
        )

    if executed < min_tests:
        raise SystemExit(
            f"{prefix}: only {executed} test(s) executed in {report} "
            f"(minimum required: {min_tests}; total={total}, skipped={len(skipped)})"
        )

    if len(skipped) > max_skips:
        skip_names = [_case_name(c) for c in skipped[:5]]
        raise SystemExit(
            f"{prefix}: {len(skipped)} test(s) skipped in {report} "
            f"(maximum allowed: {max_skips}; total={total}, executed={executed}); "
            f"sample skipped: {', '.join(skip_names)}"
        )

    print(
        f"{prefix}: {executed} test(s) executed successfully, {len(skipped)} skipped "
        f"(min_tests={min_tests}, max_skips={max_skips})"
    )


def _load_pyproject(path: Path) -> dict[str, Any]:
    if sys.version_info >= (3, 11):
        import tomllib

        with path.open("rb") as handle:
            return tomllib.load(handle)
    import tomli

    with path.open("rb") as handle:
        return tomli.load(handle)


def _resolve_module_path(base_dir: Path, module_name: str) -> Path | None:
    parts = module_name.split(".")
    file_candidate = base_dir.joinpath(*parts).with_suffix(".py")
    if file_candidate.is_file():
        return file_candidate.resolve()
    pkg_candidate = base_dir.joinpath(*parts, "__init__.py")
    if pkg_candidate.is_file():
        return pkg_candidate.resolve()
    return None


def verify_mypy_ratchet(
    pyproject: str,
    *,
    max_suppressed: int,
    targets: list[str] | None = None,
) -> None:
    if max_suppressed < 0:
        raise SystemExit(
            f"mypy-ratchet: --max-suppressed must be non-negative, got {max_suppressed}"
        )

    pyproject_path = Path(pyproject).resolve()
    try:
        data = _load_pyproject(pyproject_path)
    except Exception as exc:
        raise SystemExit(
            f"mypy-ratchet: failed to load {pyproject!r}: {exc}"
        ) from exc

    mypy_cfg = data.get("tool", {}).get("mypy", {})
    overrides = mypy_cfg.get("overrides", [])
    if not isinstance(overrides, list):
        raise SystemExit("mypy-ratchet: [tool.mypy.overrides] must be a list of tables")

    suppressed: list[str] = []
    seen: set[str] = set()
    duplicates: list[str] = []
    for entry in overrides:
        if not isinstance(entry, dict) or not entry.get("ignore_errors"):
            continue
        raw_modules = entry.get("module", [])
        if isinstance(raw_modules, str):
            raw_modules = [raw_modules]
        if not isinstance(raw_modules, list):
            continue
        for mod in raw_modules:
            if not isinstance(mod, str):
                continue
            if mod in seen:
                duplicates.append(mod)
            else:
                seen.add(mod)
                suppressed.append(mod)

    if duplicates:
        raise SystemExit(
            "mypy-ratchet: duplicate module(s) in [[tool.mypy.overrides]]: "
            + ", ".join(sorted(set(duplicates)))
        )

    if len(suppressed) > max_suppressed:
        raise SystemExit(
            f"mypy-ratchet: {len(suppressed)} module(s) suppressed with ignore_errors = true, "
            f"exceeding ceiling of {max_suppressed}. Fix type errors instead of adding new "
            f"suppressions."
        )

    if not suppressed:
        print(f"mypy-ratchet: 0 suppressed module(s) (ceiling={max_suppressed}), 0 stale")
        return

    base_dir = pyproject_path.parent
    module_paths: dict[str, Path] = {}
    missing_modules: list[str] = []
    for mod in suppressed:
        resolved = _resolve_module_path(base_dir, mod)
        if resolved is None:
            missing_modules.append(mod)
        else:
            module_paths[mod] = resolved

    if missing_modules:
        raise SystemExit(
            "mypy-ratchet: stale suppression(s) for missing module(s): "
            + ", ".join(missing_modules)
        )

    py_version = str(mypy_cfg.get("python_version", "3.10"))
    ignore_missing = bool(mypy_cfg.get("ignore_missing_imports", True))
    effective_targets = targets if targets else ["inferref"]

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".toml", encoding="utf-8", delete=False
    ) as tmp:
        tmp.write("[tool.mypy]\n")
        tmp.write(f'python_version = "{py_version}"\n')
        tmp.write(f"ignore_missing_imports = {'true' if ignore_missing else 'false'}\n")
        tmp_cfg_path = Path(tmp.name)

    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "mypy",
                "--config-file",
                str(tmp_cfg_path),
                "--no-error-summary",
                "--hide-error-context",
                *effective_targets,
            ],
            cwd=base_dir,
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        tmp_cfg_path.unlink(missing_ok=True)

    error_files: set[Path] = set()
    error_pattern = re.compile(r"^(.+?):(\d+)(?::\d+)?: error:")
    for line in proc.stdout.splitlines():
        match = error_pattern.match(line)
        if match:
            raw_path = Path(match.group(1))
            resolved_err = (
                raw_path.resolve()
                if raw_path.is_absolute()
                else (base_dir / raw_path).resolve()
            )
            error_files.add(resolved_err)

    if proc.returncode not in (0, 1) and not error_files:
        detail = (proc.stderr or proc.stdout).strip()
        raise SystemExit(
            f"mypy-ratchet: mypy exited with status {proc.returncode}: {detail}"
        )

    stale_clean = [
        mod for mod, path in module_paths.items() if path not in error_files
    ]
    if stale_clean:
        raise SystemExit(
            "mypy-ratchet: suppressed module(s) already pass mypy with 0 errors "
            "(remove them from [[tool.mypy.overrides]] and lower --max-suppressed): "
            + ", ".join(stale_clean)
        )

    print(
        f"mypy-ratchet: {len(suppressed)} suppressed module(s) "
        f"(ceiling={max_suppressed}), 0 stale"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    no_torch = sub.add_parser("no-torch")
    no_torch.add_argument("--message", required=True)

    frontend = sub.add_parser("frontend")
    frontend.add_argument("--hf-suite", default="")

    bnb = sub.add_parser("bnb-results")
    bnb.add_argument("report")

    junit = sub.add_parser("junit-results")
    junit.add_argument("report")
    junit.add_argument("--min-tests", type=int, required=True)
    junit.add_argument("--max-skips", type=int, required=True)
    junit.add_argument("--label", default="")

    ratchet = sub.add_parser("mypy-ratchet")
    ratchet.add_argument("--pyproject", default="pyproject.toml")
    ratchet.add_argument("--max-suppressed", type=int, required=True)
    ratchet.add_argument("--target", action="append", dest="targets")

    args = parser.parse_args()
    if args.command == "no-torch":
        assert_no_torch(args.message)
    elif args.command == "bnb-results":
        verify_junit_results(
            args.report,
            min_tests=8,
            max_skips=0,
            label="bitsandbytes",
        )
    elif args.command == "junit-results":
        verify_junit_results(
            args.report,
            min_tests=args.min_tests,
            max_skips=args.max_skips,
            label=args.label,
        )
    elif args.command == "mypy-ratchet":
        verify_mypy_ratchet(
            args.pyproject,
            max_suppressed=args.max_suppressed,
            targets=args.targets,
        )
    else:
        check_frontend(args.hf_suite)


if __name__ == "__main__":
    main()
