"""Small CI-only assertions shared by CircleCI Linux and Windows jobs.

Keeping Python snippets in a real file avoids CircleCI 2.1 interpreting shell
heredoc ``<<`` tokens as configuration parameter interpolation.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import xml.etree.ElementTree as ET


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
    else:
        check_frontend(args.hf_suite)


if __name__ == "__main__":
    main()
