"""Deterministic builder and verifier for the C++ LUT-Q2 kernel benchmark.

The module is host-side tooling: it generates the visible/holdout testcases
declared by ``benchmark.json``, compiles the header-only C++ engine, and runs
the benchmark cases through InferRef's comparator.  It never imports PyTorch.

Command-line usage::

    python prepare.py --workspace <dir>
    python prepare.py --build [--source engine.cpp] [--output build/lut_q2_engine]
    python prepare.py --verify [--source engine.cpp]
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from inferref.ir.paths import resolve_contained_path

BENCHMARK_DIR = Path(__file__).resolve().parent
BENCHMARK_PATH = BENCHMARK_DIR / "benchmark.json"
ADAPTER_PATH = BENCHMARK_DIR / "adapter.json"
ENGINE_SOURCE = BENCHMARK_DIR / "engine.cpp"
TASK_PATH = BENCHMARK_DIR / "TASK.md"
DEFAULT_BINARY = BENCHMARK_DIR / "build" / "lut_q2_engine"

_CODEBOOK_VALUES = (-1.0, -0.25, 0.5, 1.25)
_CODEBOOK_IDENTITY = "custom-q2/v1"
_SCALE_VALUE_ID = 2
_CODEBOOK_VALUE_ID = 3


def _ensure_repo_import_path() -> None:
    """Prefer the checkout's ``inferref`` package when running from a worktree."""

    candidates: list[Path] = [BENCHMARK_DIR, *BENCHMARK_DIR.parents]
    configured = os.environ.get("INFERREF_CPP_INCLUDE")
    if configured:
        include = Path(configured).resolve()
        candidates.append(include.parent.parent)
    for variable in ("PWD", "OLDPWD"):
        value = os.environ.get(variable)
        if value:
            candidates.append(Path(value))
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if (resolved / "inferref" / "__init__.py").is_file():
            entry = str(resolved)
            if entry not in sys.path:
                sys.path.insert(0, entry)
            return


_ensure_repo_import_path()

class PrepareError(RuntimeError):
    """Raised when building or verifying the benchmark cannot proceed."""


@dataclass(frozen=True)
class Compiler:
    """One discovered C++ compiler command prefix."""

    name: str
    command: tuple[str, ...]
    kind: str  # "gnu" or "msvc"
    env: dict[str, str] | None = None


def find_cpp_include() -> Path:
    """Locate the InferRef ``cpp/include`` directory containing ``inferref``."""

    candidates: list[Path] = []
    configured = os.environ.get("INFERREF_CPP_INCLUDE")
    if configured:
        candidates.append(Path(configured))
    for start in (BENCHMARK_DIR, Path.cwd()):
        for parent in (start, *start.parents):
            candidates.append(parent / "cpp" / "include")
    for entry in sys.path:
        if not entry:
            continue
        base = Path(entry)
        candidates.append(base / "cpp" / "include")
        candidates.append(base.parent / "cpp" / "include")
    for variable in ("PWD", "OLDPWD"):
        value = os.environ.get(variable)
        if value:
            candidates.append(Path(value) / "cpp" / "include")
    try:
        import inferref
    except Exception:
        pass
    else:
        package_root = Path(inferref.__file__).resolve().parents[1]
        candidates.append(package_root / "cpp" / "include")
    seen: set[Path] = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        if (resolved / "inferref" / "irtensor.hpp").is_file():
            return resolved
    raise PrepareError(
        "cannot locate cpp/include/inferref/irtensor.hpp; set "
        "INFERREF_CPP_INCLUDE or run from the InferRef checkout"
    )


def _msvc_candidate() -> Compiler | None:
    """Discover an MSVC toolchain and the Windows SDK include/lib paths."""

    cl = shutil.which("cl")
    if cl and os.environ.get("INCLUDE") and os.environ.get("LIB"):
        return Compiler(name="msvc", command=(cl,), kind="msvc")
    vswhere = Path(
        os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    ) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if not vswhere.is_file():
        return None
    completed = subprocess.run(
        [
            str(vswhere),
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        shell=False,
        timeout=20,
        check=False,
    )
    if completed.returncode != 0 or not completed.stdout.strip():
        return None
    installation = Path(completed.stdout.strip())
    msvc_roots = sorted(installation.glob("VC/Tools/MSVC/*"), reverse=True)
    msvc_root = next((root for root in msvc_roots if (root / "include").is_dir()), None)
    if msvc_root is None:
        return None
    cl_candidates = sorted(msvc_root.glob("bin/Hostx64/x64/cl.exe"))
    if not cl_candidates:
        return None
    cl_path = cl_candidates[0]
    sdk_roots: list[Path] = [
        Path(os.environ.get("WindowsSdkDir", "")),
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
        / "Windows Kits" / "10",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        / "Windows Kits" / "10",
    ]
    if sys.platform == "win32":
        try:
            import winreg
        except ImportError:
            pass
        else:
            try:
                with winreg.OpenKey(
                    winreg.HKEY_LOCAL_MACHINE,
                    r"SOFTWARE\Microsoft\Windows Kits\Installed Roots",
                ) as key:
                    kits_root, _ = winreg.QueryValueEx(key, "KitsRoot10")
            except OSError:
                pass
            else:
                sdk_roots.insert(0, Path(kits_root))
    sdk_version: Path | None = None
    for sdk_root in sdk_roots:
        if not sdk_root or not sdk_root.is_dir():
            continue
        for version in sorted((sdk_root / "Include").glob("*"), reverse=True):
            if (version / "ucrt").is_dir() and (version / "um").is_dir():
                sdk_version = version
                break
        if sdk_version is not None:
            break
    if sdk_version is None:
        return None
    sdk_lib_root = sdk_version.parent.parent / "Lib" / sdk_version.name
    libs = [
        msvc_root / "lib" / "x64",
        sdk_lib_root / "ucrt" / "x64",
        sdk_lib_root / "um" / "x64",
    ]
    if not all(path.is_dir() for path in libs):
        return None
    environment = os.environ.copy()
    environment["INCLUDE"] = os.pathsep.join(
        str(path)
        for path in (
            msvc_root / "include",
            sdk_version / "ucrt",
            sdk_version / "um",
            sdk_version / "shared",
        )
    )
    environment["LIB"] = os.pathsep.join(str(path) for path in libs)
    environment["PATH"] = str(cl_path.parent) + os.pathsep + environment.get("PATH", "")
    return Compiler(name="msvc", command=(str(cl_path),), kind="msvc", env=environment)


def compiler_candidates() -> list[Compiler]:
    """Return compiler candidates in deterministic preference order."""

    candidates: list[Compiler] = []
    configured = os.environ.get("INFERREF_CXX")
    if configured:
        parts = tuple(shlex.split(configured))
        if parts:
            kind = "msvc" if Path(parts[0]).name.lower() in {"cl", "cl.exe"} else "gnu"
            candidates.append(Compiler(name=configured, command=parts, kind=kind))
    if os.name == "nt":
        msvc = _msvc_candidate()
        if msvc is not None:
            candidates.append(msvc)
        for name, command in (
            ("g++", ("g++",)),
            ("clang++", ("clang++",)),
            ("zig-c++", ("zig", "c++")),
            ("c++", ("c++",)),
        ):
            if shutil.which(command[0]):
                candidates.append(Compiler(name=name, command=command, kind="gnu"))
    else:
        for name, command in (
            ("g++", ("g++",)),
            ("clang++", ("clang++",)),
            ("zig-c++", ("zig", "c++")),
            ("c++", ("c++",)),
        ):
            if shutil.which(command[0]):
                candidates.append(Compiler(name=name, command=command, kind="gnu"))
    return candidates


def _compile_with(
    compiler: Compiler,
    source: Path,
    output: Path,
    include_dir: Path,
    timeout_s: float,
) -> Path:
    source = source.resolve()
    output = output.resolve()
    if not source.is_file():
        raise PrepareError(f"engine source does not exist: {source}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="inferref-lutq2-build-") as temporary:
        temp_root = Path(temporary)
        executable_name = "engine.exe" if os.name == "nt" else "engine"
        temp_output = temp_root / executable_name
        if compiler.kind == "msvc":
            command = [
                *compiler.command,
                "/nologo",
                "/std:c++17",
                "/EHsc",
                "/Brepro",
                f"/I{include_dir}",
                str(source),
                f"/Fe:{temp_output}",
            ]
        else:
            command = [
                *compiler.command,
                "-std=c++17",
                "-I",
                str(include_dir),
                str(source),
                "-o",
                str(temp_output),
            ]
        try:
            completed = subprocess.run(
                command,
                cwd=temp_root,
                env=compiler.env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                shell=False,
                timeout=timeout_s,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise PrepareError(f"failed to run {compiler.name}: {exc}") from exc
        if completed.returncode != 0 or not temp_output.is_file():
            detail = (completed.stderr or completed.stdout or "").strip()
            raise PrepareError(
                f"{compiler.name} failed with exit code {completed.returncode}: "
                f"{detail[:2048]}"
            )
        shutil.copyfile(temp_output, output)
    if os.name != "nt":
        os.chmod(output, 0o755)
    return output


def find_compiler(
    include_dir: Path | None = None, *, timeout_s: float = 120.0
) -> Compiler | None:
    """Return the first compiler that can build a trivial C++17 program."""

    include = include_dir or find_cpp_include()
    with tempfile.TemporaryDirectory(prefix="inferref-lutq2-probe-") as temporary:
        probe_source = Path(temporary) / "probe.cpp"
        probe_source.write_text(
            "#include <vector>\nint main() { std::vector<int> v; return int(v.size()); }\n",
            encoding="utf-8",
        )
        for compiler in compiler_candidates():
            try:
                _compile_with(
                    compiler,
                    probe_source,
                    Path(temporary) / "probe-bin",
                    include,
                    timeout_s,
                )
            except PrepareError:
                continue
            return compiler
    return None


def build_engine(
    source: str | Path = ENGINE_SOURCE,
    output: str | Path = DEFAULT_BINARY,
    *,
    include_dir: str | Path | None = None,
    compiler: Compiler | None = None,
    timeout_s: float = 120.0,
) -> Path:
    """Compile one C++ engine source and return the executable path."""

    include = Path(include_dir).resolve() if include_dir else find_cpp_include()
    source_path = Path(source)
    output_path = Path(output)
    if compiler is not None:
        return _compile_with(
            compiler, source_path, output_path, include, timeout_s
        )
    errors: list[str] = []
    for candidate in compiler_candidates():
        try:
            return _compile_with(
                candidate, source_path, output_path, include, timeout_s
            )
        except PrepareError as exc:
            errors.append(str(exc))
    raise PrepareError(
        "no usable C++17 compiler found"
        + (": " + " | ".join(errors) if errors else "")
    )


def _case_parameters(case: dict[str, Any]) -> tuple[int, tuple[int, int], int]:
    shape = case["shape"]
    if len(shape) != 2:
        raise PrepareError(f"case {case['id']} shape must be rank-2")
    return int(case["seed"]), (int(shape[0]), int(shape[1])), int(
        case["params"]["group_size"]
    )


def make_case_data(
    seed: int, shape: tuple[int, int], group_size: int
) -> tuple[Any, dict[str, Any]]:
    """Build deterministic LUT-Q2 case arrays and its descriptor."""

    import numpy as np

    from inferref.quantization.spec import QuantizationSpec

    rows, columns = shape
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, 4, size=(rows, columns), dtype=np.uint8)
    block_count = (rows * columns + group_size - 1) // group_size
    scales = rng.uniform(0.01, 0.25, size=(block_count,)).astype(np.float32)
    codebook = np.asarray(_CODEBOOK_VALUES, dtype=np.float32)
    spec = QuantizationSpec(
        logical_shape=(rows, columns),
        scale_value_id=_SCALE_VALUE_ID,
        granularity="per_block",
        group_size=group_size,
        scheme="lut-q2/v1",
        storage_dtype="uint2",
        rounding="none",
        saturation="none",
        codebook_value_id=_CODEBOOK_VALUE_ID,
        codebook=_CODEBOOK_IDENTITY,
    )
    return spec, {
        "codes": codes,
        "scales": scales,
        "codebook": codebook,
        "spec": spec,
    }


def _tensor_metadata(path: Path) -> dict[str, Any]:
    from inferref.tensor import codec

    return codec.read(path).to_metadata()


def generate_case(
    case_id: str,
    seed: int,
    shape: tuple[int, int],
    group_size: int,
    destination: str | Path,
) -> Path:
    """Write one valid standalone testcase 0.4 directory for *case_id*."""

    import numpy as np

    from inferref.quantization.reference import dequantize_lut
    from inferref.tensor import codec
    from inferref.testcase.requirements import derive_requirements

    root = Path(destination)
    if root.exists() and any(root.iterdir()):
        raise PrepareError(f"case directory is not empty: {root}")
    root.mkdir(parents=True, exist_ok=True)
    spec, arrays = make_case_data(seed, shape, group_size)
    codes_path = codec.write_array(
        root / "inputs" / "codes.irtensor", arrays["codes"], dtype="uint2"
    )
    scales_path = codec.write_array(
        root / "quantization_parameters" / "v2.irtensor", arrays["scales"]
    )
    codebook_path = codec.write_array(
        root / "quantization_parameters" / "v3.irtensor", arrays["codebook"]
    )
    weight = dequantize_lut(
        codec.read(codes_path),
        spec,
        values={
            _SCALE_VALUE_ID: codec.read(scales_path),
            _CODEBOOK_VALUE_ID: codec.read(codebook_path),
        },
    )
    weight_path = codec.write_array(
        root / "reference" / "weight.irtensor",
        np.asarray(weight, dtype=np.float32),
    )
    codes_meta = _tensor_metadata(codes_path)
    scales_meta = _tensor_metadata(scales_path)
    codebook_meta = _tensor_metadata(codebook_path)
    weight_meta = _tensor_metadata(weight_path)
    spec_document = spec.to_dict()
    manifest: dict[str, Any] = {
        "format": "inferref-testcase",
        "format_version": "0.4",
        "name": case_id,
        "origin": {"generator": "examples/agent_eval/cpp_lut_q2_kernel/prepare.py"},
        "reproducible": True,
        "inputs": [
            {
                "name": "codes",
                "value_id": 1,
                "payload": "inputs/codes.irtensor",
                **codes_meta,
                "quantization": spec_document,
            }
        ],
        "outputs": [
            {
                "name": "weight",
                "value_id": 4,
                "payload": "reference/weight.irtensor",
                **weight_meta,
            }
        ],
        "nodes": [],
        "values": [
            {
                "id": 1,
                **codes_meta,
                "role": "activation",
                "quantization": spec_document,
            },
            {"id": _SCALE_VALUE_ID, **scales_meta, "role": "parameter"},
            {"id": _CODEBOOK_VALUE_ID, **codebook_meta, "role": "parameter"},
            {"id": 4, **weight_meta, "role": "output"},
        ],
        "quantization_parameters": [
            {
                "value_id": _SCALE_VALUE_ID,
                "name": "v2",
                "payload": "quantization_parameters/v2.irtensor",
                **scales_meta,
            },
            {
                "value_id": _CODEBOOK_VALUE_ID,
                "name": "v3",
                "payload": "quantization_parameters/v3.irtensor",
                **codebook_meta,
            },
        ],
    }
    manifest["requirements"] = derive_requirements(manifest)
    (root / "testcase.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return root


def benchmark_cases() -> list[dict[str, Any]]:
    """Return visible first, then holdout case declarations from benchmark.json."""

    document = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    cases = document["cases"]
    return [cases["visible"], *cases["holdouts"]]


def generate_benchmark_cases(destination: str | Path) -> dict[str, Path]:
    """Generate visible and holdout testcases below *destination*."""

    root = Path(destination)
    generated: dict[str, Path] = {}
    for case in benchmark_cases():
        seed, shape, group_size = _case_parameters(case)
        generated[str(case["id"])] = generate_case(
            str(case["id"]), seed, shape, group_size, root / str(case["id"])
        )
    return generated


def run_engine(
    binary: str | Path,
    testcase: str | Path,
    output: str | Path,
    *,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Execute the compiled engine on one testcase directory."""

    try:
        completed = subprocess.run(
            [
                str(Path(binary).resolve()),
                "--testcase",
                str(Path(testcase).resolve()),
                "--output",
                str(Path(output).resolve()),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            shell=False,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"returncode": None, "stdout": "", "stderr": str(exc)}
    return {
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def verify_case(
    binary: str | Path,
    testcase: str | Path,
    output: str | Path,
    *,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Run one case and compare the engine output against the testcase reference."""

    from inferref.compare.compare import compare_testcase

    execution = run_engine(binary, testcase, output, timeout_s=timeout_s)
    if execution["returncode"] != 0:
        return {
            "status": "execution_error",
            "execution": execution,
            "max_abs_error": None,
        }
    report = compare_testcase(testcase, output)
    max_abs_error = None
    if report.comparisons and report.comparisons[0].metrics is not None:
        max_abs_error = report.comparisons[0].metrics.max_abs_error
    return {
        "status": report.status,
        "execution": execution,
        "max_abs_error": max_abs_error,
    }


def verify_benchmark(
    source: str | Path = ENGINE_SOURCE,
    *,
    include_dir: str | Path | None = None,
    compiler: Compiler | None = None,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Build *source* and run the visible and holdout cases in a temp directory."""

    with tempfile.TemporaryDirectory(prefix="inferref-lutq2-verify-") as temporary:
        root = Path(temporary)
        binary = build_engine(
            source,
            root / "build" / "lut_q2_engine",
            include_dir=include_dir,
            compiler=compiler,
            timeout_s=timeout_s,
        )
        cases = generate_benchmark_cases(root / "cases")
        results: dict[str, Any] = {}
        for case_id, testcase in cases.items():
            outcome = verify_case(binary, testcase, root / "outputs" / case_id)
            results[case_id] = {
                "status": outcome["status"],
                "max_abs_error": outcome["max_abs_error"],
            }
    passed = all(item["status"] == "pass" for item in results.values())
    return {"passed": passed, "cases": results}


def write_workspace(destination: str | Path) -> Path:
    """Copy only the Agent-visible workspace template files."""

    document = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    root = Path(destination).resolve()
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise PrepareError(f"workspace is not empty: {root}")
    root.mkdir(parents=True, exist_ok=True)
    for relative in document["workspace_template"]:
        source = resolve_contained_path(
            BENCHMARK_DIR, relative, kind="workspace template"
        )
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    return root


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", help="write the Agent-visible workspace")
    parser.add_argument("--build", action="store_true", help="compile engine source")
    parser.add_argument("--verify", action="store_true", help="build and run all cases")
    parser.add_argument("--source", default=str(ENGINE_SOURCE))
    parser.add_argument("--output", default=None)
    parser.add_argument("--include", default=None)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        if args.workspace:
            root = write_workspace(args.workspace)
            print(f"Wrote blind Agent evaluation workspace to {root}")
            return 0
        if args.verify:
            result = verify_benchmark(
                args.source,
                include_dir=args.include,
                timeout_s=args.timeout_s,
            )
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0 if result["passed"] else 1
        if args.build:
            output = args.output or str(DEFAULT_BINARY)
            binary = build_engine(
                args.source,
                output,
                include_dir=args.include,
                timeout_s=args.timeout_s,
            )
            print(f"Built {binary}")
            return 0
    except PrepareError as exc:
        print(f"prepare.py: {exc}", file=sys.stderr)
        return 1
    print("prepare.py: nothing to do; pass --workspace, --build, or --verify")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
