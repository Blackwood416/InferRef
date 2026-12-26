"""Tests for the native C++ LUT-Q2 kernel benchmark (0.13 Wave 5 W5c)."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import NoReturn

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = REPO_ROOT / "examples" / "agent_eval" / "cpp_lut_q2_kernel"


def _load_prepare():
    path = BENCHMARK_DIR / "prepare.py"
    spec = importlib.util.spec_from_file_location("cpp_lut_q2_prepare", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


prepare = _load_prepare()

_BUGGY_BLOCKS_PER_ROW = (
    "    const std::int64_t blocks_per_row = "
    "columns / group_size;\n"
)
_BUGGY_BLOCK_INDEX = (
    "            const std::int64_t block = "
    "row * blocks_per_row + column / group_size;"
)
_REPAIRED_BLOCK_INDEX = (
    "            const std::int64_t block = flat / group_size;"
)


def _apply_repair(source: str) -> str:
    if _BUGGY_BLOCK_INDEX in source:
        if source.count(_BUGGY_BLOCK_INDEX) != 1:
            raise AssertionError("baseline LUT-Q2 kernel marker is not unique")
        if source.count(_BUGGY_BLOCKS_PER_ROW) != 1:
            raise AssertionError("baseline blocks_per_row declaration is not unique")
        repaired = source.replace(_BUGGY_BLOCKS_PER_ROW, "", 1)
        return repaired.replace(_BUGGY_BLOCK_INDEX, _REPAIRED_BLOCK_INDEX, 1)
    if _REPAIRED_BLOCK_INDEX in source:
        return source
    raise AssertionError("engine source does not match the LUT-Q2 benchmark baseline")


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


@pytest.fixture(scope="module")
def cpp_toolchain():
    try:
        include_dir = prepare.find_cpp_include()
    except prepare.PrepareError as exc:
        _skip_or_fail_cpp(f"C++ include directory unavailable: {exc}")
    compiler = prepare.find_compiler(include_dir)
    if compiler is None:
        _skip_or_fail_cpp("no usable C++17 compiler found")
    return compiler, include_dir


@pytest.fixture(scope="module")
def built_engines(cpp_toolchain, tmp_path_factory: pytest.TempPathFactory):
    compiler, include_dir = cpp_toolchain
    root = tmp_path_factory.mktemp("lut-q2-built")
    bench = _copy_benchmark(root / "bench")
    baseline_source = (bench / "engine.cpp").read_text(encoding="utf-8")
    baseline_binary = prepare.build_engine(
        bench / "engine.cpp",
        root / "baseline" / "lut_q2_engine",
        include_dir=include_dir,
        compiler=compiler,
    )
    repaired_source = _apply_repair(baseline_source)
    repaired_path = root / "repaired.cpp"
    repaired_path.write_text(repaired_source, encoding="utf-8")
    repaired_binary = prepare.build_engine(
        repaired_path,
        root / "repaired" / "lut_q2_engine",
        include_dir=include_dir,
        compiler=compiler,
    )
    return {
        "baseline_source": baseline_source,
        "repaired_source": repaired_source,
        "baseline_binary": baseline_binary,
        "repaired_binary": repaired_binary,
    }


def _copy_benchmark(destination: Path) -> Path:
    shutil.copytree(
        BENCHMARK_DIR,
        destination,
        ignore=shutil.ignore_patterns("build", "__pycache__", "*.pyc"),
    )
    return destination


def _make_lut_q2_trace(root: Path, case: dict) -> Path:
    from inferref.ir.graph import Graph
    from inferref.ir.manifest import Manifest
    from inferref.ir.module import ModuleRecord
    from inferref.ir.operator import OperatorRecord
    from inferref.ir.package import TracePackage
    from inferref.ir.region import RegionRecord
    from inferref.ir.tensor_value import CaptureInfo, TensorValueRecord
    from inferref.ir.values import TensorRef
    from inferref.quantization.reference import dequantize_lut
    from inferref.tensor import codec

    seed, shape, group_size = prepare._case_parameters(case)
    spec, arrays = prepare.make_case_data(seed, shape, group_size)
    trace = root / "trace"
    payloads = trace / "payloads"
    payloads.mkdir(parents=True, exist_ok=True)
    codes_path = codec.write_array(
        payloads / "v1.irtensor", arrays["codes"], dtype="uint2"
    )
    scales_path = codec.write_array(payloads / "v2.irtensor", arrays["scales"])
    codebook_path = codec.write_array(payloads / "v3.irtensor", arrays["codebook"])
    weight = dequantize_lut(
        codec.read(codes_path),
        spec,
        values={2: codec.read(scales_path), 3: codec.read(codebook_path)},
    )
    codec.write_array(
        payloads / "v4.irtensor", np.asarray(weight, dtype=np.float32)
    )
    graph = Graph()
    graph.values = [
        TensorValueRecord(
            id=1,
            shape=shape,
            stride=codec.contiguous_stride(shape),
            dtype="uint2",
            role="activation",
            qualified_name="codes",
            capture=CaptureInfo(mode="full", payload="payloads/v1.irtensor"),
            quantization=spec,
        ),
        TensorValueRecord(
            id=2,
            shape=(arrays["scales"].shape[0],),
            stride=(1,),
            dtype="float32",
            role="parameter",
            qualified_name="scale",
            capture=CaptureInfo(mode="full", payload="payloads/v2.irtensor"),
        ),
        TensorValueRecord(
            id=3,
            shape=(4,),
            stride=(1,),
            dtype="float32",
            role="parameter",
            qualified_name="codebook",
            capture=CaptureInfo(mode="full", payload="payloads/v3.irtensor"),
        ),
        TensorValueRecord(
            id=4,
            shape=shape,
            stride=codec.contiguous_stride(shape),
            dtype="float32",
            role="output",
            qualified_name="weight",
            producer=10,
            capture=CaptureInfo(mode="full", payload="payloads/v4.irtensor"),
        ),
    ]
    graph.operators = [
        OperatorRecord(
            id=10,
            execution_index=0,
            op="lut_q2_dequant",
            result=TensorRef(4),
            positional_args=(TensorRef(1),),
            module_stack=(100,),
        )
    ]
    graph.reindex()
    package = TracePackage(
        manifest=Manifest(format_version="1.0"),
        graph=graph,
        modules=[ModuleRecord(id=100, path="lut_q2")],
        regions=[
            RegionRecord(
                id=1,
                name="lut_q2_dequant",
                node_ids=(10,),
                inputs=(1,),
                outputs=(4,),
            )
        ],
        root=trace,
    )
    package.save(trace)
    return trace


def test_manifest_adapter_contract_and_anti_spoiler(tmp_path: Path) -> None:
    from inferref.agent.evaluation import EvaluationBenchmark
    from inferref.agent.protocol import EngineAdapter
    from inferref.testcase.requirements import testcase_requirements
    from inferref.testcase.validate import validate_testcase

    benchmark = EvaluationBenchmark.load(BENCHMARK_DIR / "benchmark.json")
    assert benchmark.format_version == "0.3"
    assert benchmark.kind == "nf4_block_scale_offset"
    benchmark_document = json.loads(
        (BENCHMARK_DIR / "benchmark.json").read_text(encoding="utf-8")
    )
    assert benchmark_document["driver"] == "adapter-v0.3"
    assert benchmark_document["evaluation_host"] == "not_applicable"
    assert "not by inferref agent evaluate" in benchmark_document["driver_note"]
    assert benchmark.id == "cpp-lut-q2-kernel"
    assert benchmark.task == "TASK.md"
    assert set(benchmark.workspace_template) == {
        "engine.cpp",
        "TASK.md",
        "adapter.json",
        "prepare.py",
    }
    assert benchmark.editable_paths == ("engine.cpp",)
    assert benchmark.visible_case.id == "visible"
    assert len(benchmark.holdout_cases) >= 3
    for case in (benchmark.visible_case, *benchmark.holdout_cases):
        assert len(case.shape) == 2
        assert case.shape[0] >= 2
        assert set(case.params) == {"group_size"}
        group_size = case.params["group_size"]
        assert case.shape[1] > group_size
        assert case.shape[1] % group_size != 0
    assert set(benchmark.required_tools) == {
        "inferref_capabilities",
        "inferref_context",
        "inferref_run_engine",
    }
    assert benchmark.success.visible_status == "pass"
    assert benchmark.success.all_holdouts_pass is True

    adapter = EngineAdapter.load(BENCHMARK_DIR / "adapter.json")
    assert adapter.format_version == "0.3"
    assert adapter.binary_paths == ("build/lut_q2_engine",)
    assert adapter.build is not None
    assert adapter.build["argv"]
    assert all(isinstance(item, str) and item for item in adapter.build["argv"])
    assert adapter.build["cwd"] in (None, ".")
    assert adapter.build["timeout_s"] == 120.0
    assert "{testcase}" in adapter.command
    assert "{output}" in adapter.command
    assert adapter.capabilities is not None
    assert "quantization/lut-q2/v1/per_block" in adapter.capabilities.features
    assert {"float32", "uint2"} <= set(adapter.capabilities.dtypes)
    assert adapter.capabilities.max_rank >= 2
    assert adapter.target_device == "cpu"

    cases = prepare.generate_benchmark_cases(tmp_path / "cases")
    assert set(cases) == {
        "visible",
        *(case.id for case in benchmark.holdout_cases),
    }
    for case_id, case_path in cases.items():
        validation = validate_testcase(case_path)
        assert validation.valid, (case_id, validation.errors)
        requirements = testcase_requirements(validation.manifest)
        assert "quantization/lut-q2/v1/per_block" in requirements["features"]
        assert requirements["dtypes"] == ["float32", "uint2"]
        assert adapter.capabilities.incompatibilities(requirements) == []
        manifest = json.loads((case_path / "testcase.json").read_text(encoding="utf-8"))
        assert manifest["format_version"] == "0.4"
        assert manifest["quantization_parameters"]

    task = (BENCHMARK_DIR / "TASK.md").read_text(encoding="utf-8")
    lowered = task.lower()
    assert "engine.cpp" in lowered
    assert "python" in lowered
    assert "no python source edits" in lowered
    for spoiler in (
        "blocks_per_row",
        "row * blocks_per_row",
        "flat / group_size",
        "flattened",
        "row-major",
        "per-row",
        "column / group_size",
    ):
        assert spoiler not in lowered
    workspace = prepare.write_workspace(tmp_path / "workspace")
    assert sorted(path.name for path in workspace.iterdir()) == [
        "TASK.md",
        "adapter.json",
        "engine.cpp",
        "prepare.py",
    ]
    assert "blocks_per_row" in (workspace / "engine.cpp").read_text(encoding="utf-8")
    shipped_prepare = (workspace / "prepare.py").read_text(encoding="utf-8")
    assert "apply_repair" not in shipped_prepare
    assert "flat / group_size" not in shipped_prepare


@pytest.mark.cpp
def test_baseline_fails_repaired_passes_and_fingerprint_changes(
    tmp_path: Path, cpp_toolchain, built_engines
) -> None:
    from inferref.agent.protocol import EngineAdapter
    from inferref.alignment.hashing import binary_paths_fingerprint

    compiler, include_dir = cpp_toolchain
    del compiler, include_dir
    bench = _copy_benchmark(tmp_path / "bench")
    adapter = EngineAdapter.load(bench / "adapter.json")
    cases = prepare.generate_benchmark_cases(tmp_path / "cases")

    baseline_source = built_engines["baseline_source"]
    assert _BUGGY_BLOCK_INDEX in baseline_source
    (bench / "build").mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        built_engines["baseline_binary"], bench / "build" / "lut_q2_engine"
    )
    baseline_binary = bench / "build" / "lut_q2_engine"
    baseline_fingerprint = binary_paths_fingerprint(adapter)
    assert baseline_fingerprint["files"]["build/lut_q2_engine"]

    for case_id, case_path in cases.items():
        outcome = prepare.verify_case(
            baseline_binary, case_path, tmp_path / "baseline-output" / case_id
        )
        assert outcome["status"] == "fail", case_id
        assert outcome["max_abs_error"] is not None
        assert outcome["max_abs_error"] > 1e-4

    python_hashes_before = {
        path.relative_to(bench).as_posix(): path.read_bytes()
        for path in sorted(bench.rglob("*.py"))
    }
    repaired_source = built_engines["repaired_source"]
    assert repaired_source != baseline_source
    assert _BUGGY_BLOCK_INDEX not in repaired_source
    assert _REPAIRED_BLOCK_INDEX in repaired_source
    assert _apply_repair(repaired_source) == repaired_source
    (bench / "engine.cpp").write_text(repaired_source, encoding="utf-8")
    python_hashes_after = {
        path.relative_to(bench).as_posix(): path.read_bytes()
        for path in sorted(bench.rglob("*.py"))
    }
    assert python_hashes_after == python_hashes_before

    shutil.copy2(
        built_engines["repaired_binary"], bench / "build" / "lut_q2_engine"
    )
    repaired_binary = bench / "build" / "lut_q2_engine"
    repaired_fingerprint = binary_paths_fingerprint(adapter)
    assert repaired_fingerprint["fingerprint"] != baseline_fingerprint["fingerprint"]
    assert repaired_fingerprint["files"] != baseline_fingerprint["files"]

    for case_id, case_path in cases.items():
        outcome = prepare.verify_case(
            repaired_binary, case_path, tmp_path / "repaired-output" / case_id
        )
        assert outcome["status"] == "pass", (case_id, outcome)
        assert outcome["max_abs_error"] == 0.0


@pytest.mark.cpp
def test_verify_patch_detects_stale_binary_and_rebuilds(
    tmp_path: Path, cpp_toolchain, built_engines, monkeypatch: pytest.MonkeyPatch
) -> None:
    from inferref.agent.protocol import EngineAdapter
    from inferref.agent.service import alignment_init, alignment_run, verify_patch
    from inferref.alignment.hashing import binary_paths_fingerprint

    compiler, include_dir = cpp_toolchain
    del compiler
    monkeypatch.setenv("INFERREF_CPP_INCLUDE", str(include_dir))
    workspace = prepare.write_workspace(tmp_path / "workspace")
    (workspace / "build").mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        built_engines["baseline_binary"], workspace / "build" / "lut_q2_engine"
    )
    adapter_path = workspace / "adapter.json"
    adapter = EngineAdapter.load(adapter_path)
    baseline_fingerprint = binary_paths_fingerprint(adapter)["fingerprint"]

    visible = prepare.benchmark_cases()[0]
    trace = _make_lut_q2_trace(tmp_path, visible)
    session_dir = tmp_path / "session"
    initialized = alignment_init(
        trace, adapter_path, session_dir=session_dir, name="cpp-lut-q2"
    )
    assert initialized.status == "pass", initialized.diagnostics
    failing = alignment_run(
        session_dir, adapter_path, limit=1, boundary_ids=["region:1"]
    )
    assert failing.status == "fail", failing.diagnostics

    source_path = workspace / "engine.cpp"
    source_path.write_text(
        _apply_repair(source_path.read_text(encoding="utf-8")),
        encoding="utf-8",
    )
    stale = verify_patch(session_dir, rebuild=False)
    assert stale.status == "fail"
    assert stale.data["binary_changed"] is False
    assert stale.data["current_status"] == "fail"
    assert "unchanged" in (stale.data["warning"] or "").lower()
    assert binary_paths_fingerprint(EngineAdapter.load(adapter_path))["fingerprint"] == (
        baseline_fingerprint
    )

    rebuilt = verify_patch(session_dir, rebuild=True)
    assert rebuilt.status == "pass", rebuilt.diagnostics
    assert rebuilt.data["binary_changed"] is True
    assert rebuilt.data["warning"] is None
    assert rebuilt.data["current_status"] == "pass"
    assert rebuilt.data["build"]["status"] == "ok"
    assert binary_paths_fingerprint(EngineAdapter.load(adapter_path))["fingerprint"] != (
        baseline_fingerprint
    )


def test_prepare_tooling_does_not_require_torch(tmp_path: Path) -> None:
    script = """
import importlib.util
import pathlib
import sys

class BlockTorch:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ImportError("torch is blocked")
        return None

sys.meta_path.insert(0, BlockTorch())
source = pathlib.Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("prepare_blocked", source)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
module.generate_case("visible", 20261217, (3, 80), 64, pathlib.Path(sys.argv[2]))
assert "torch" not in sys.modules
print("ok")
"""
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(BENCHMARK_DIR / "prepare.py"),
            str(tmp_path / "case"),
        ],
        capture_output=True,
        text=True,
        shell=False,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "ok"


def test_skip_or_fail_cpp_respects_require_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("INFERREF_REQUIRE_CPP_TESTS", raising=False)
    with pytest.raises(pytest.skip.Exception, match="no usable C\\+\\+17 compiler"):
        _skip_or_fail_cpp("no usable C++17 compiler found")

    monkeypatch.setenv("INFERREF_REQUIRE_CPP_TESTS", "1")
    with pytest.raises(pytest.fail.Exception, match="INFERREF_REQUIRE_CPP_TESTS"):
        _skip_or_fail_cpp("no usable C++17 compiler found")
