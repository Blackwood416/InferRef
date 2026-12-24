"""Cross-language agreement for the C++ testcase 0.4 quantization ABI.

The Python reference is the only source of truth for these fixtures: the
generator writes float32 bit-pattern expectations, and the C++ self-test must
reproduce them exactly.  The committed fixtures under
``tests/fixtures/cpp_quantization_goldens`` make regeneration reviewable and
prove that ``scripts/generate_cpp_golden.py`` is deterministic.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from inferref.quantization import QuantizationError, QuantizationSpec, dequantize
from inferref.tensor import codec
from inferref.testcase.validate import validate_testcase

REPO_ROOT = Path(__file__).resolve().parents[2]
GENERATOR = REPO_ROOT / "scripts" / "generate_cpp_golden.py"
FIXTURE_ROOT = REPO_ROOT / "tests" / "fixtures" / "cpp_quantization_goldens"
SCALED_FP8_SCHEMES = ("scaled-fp8-e4m3fn/v1", "scaled-fp8-e5m2/v1")
SCALED_FP8_GRANULARITIES = ("per_tensor", "per_axis", "per_group", "per_block")
MLX_AFFINE_SCHEMES = (
    "mlx-affine-uint2/v1",
    "mlx-affine-uint3/v1",
    "mlx-affine-uint4/v1",
    "mlx-affine-uint5/v1",
    "mlx-affine-uint6/v1",
    "mlx-affine-uint8/v1",
)
MLX_AFFINE_STORAGE = {
    "mlx-affine-uint2/v1": "uint2",
    "mlx-affine-uint3/v1": "uint8",
    "mlx-affine-uint4/v1": "uint4",
    "mlx-affine-uint5/v1": "uint8",
    "mlx-affine-uint6/v1": "uint8",
    "mlx-affine-uint8/v1": "uint8",
}
MLX_GROUP_SIZES = (32, 64, 128)
MLX_PARAMETER_DTYPES = ("float32", "float16", "bfloat16")
MLX_MICROSCALING_SCHEMES = (
    "mlx-mxfp4/v1",
    "mlx-mxfp8/v1",
    "mlx-nvfp4/v1",
)
MLX_MICROSCALING_STORAGE = {
    "mlx-mxfp4/v1": "uint4",
    "mlx-mxfp8/v1": "float8_e4m3fn",
    "mlx-nvfp4/v1": "uint4",
}
MLX_MICROSCALING_SCALE_DTYPE = {
    "mlx-mxfp4/v1": "uint8",
    "mlx-mxfp8/v1": "uint8",
    "mlx-nvfp4/v1": "float8_e4m3fn",
}
MLX_MICROSCALING_GROUP = {
    "mlx-mxfp4/v1": 32,
    "mlx-mxfp8/v1": 32,
    "mlx-nvfp4/v1": 16,
}


def _generate(destination: Path) -> Path:
    """Run the generator for quantization goldens only (tensor fixtures go elsewhere)."""

    env = dict(os.environ)
    env["PYTHONPATH"] = (
        str(REPO_ROOT)
        + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    )
    subprocess.run(
        [
            sys.executable,
            str(GENERATOR),
            str(destination / "tensors"),
            "--quantization-goldens",
            str(destination / "goldens"),
        ],
        cwd=REPO_ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return destination / "goldens"


def _relative_files(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_generator_is_deterministic(tmp_path: Path) -> None:
    first = _generate(tmp_path / "first")
    second = _generate(tmp_path / "second")
    assert _relative_files(first) == _relative_files(second)


def test_committed_fixtures_match_generator(tmp_path: Path) -> None:
    generated = _generate(tmp_path / "committed")
    assert generated.is_dir(), "generator did not write quantization goldens"
    assert _relative_files(generated) == _relative_files(FIXTURE_ROOT), (
        "committed goldens are stale; regenerate them with "
        "scripts/generate_cpp_golden.py <tmp> --quantization-goldens "
        "tests/fixtures/cpp_quantization_goldens"
    )


def _golden_cases() -> list[dict]:
    return json.loads((FIXTURE_ROOT / "goldens.json").read_text(encoding="utf-8"))["cases"]


def _assert_input_bits(
    case_name: str,
    case_dir: Path,
    manifest: dict,
    values: dict,
    role_name: str,
    expected_bits: list[str],
) -> None:
    input_role = next(
        item for item in manifest["inputs"] if item["name"] == role_name
    )
    codes = codec.read(case_dir / input_role["payload"])
    spec = QuantizationSpec.from_dict(input_role["quantization"])
    expected = dequantize(codes, spec, values=values)
    actual_bits = [
        int(bits)
        for bits in np.ascontiguousarray(expected).reshape(-1).view(np.uint32)
    ]
    assert actual_bits == [int(bits, 16) for bits in expected_bits], (
        case_name,
        role_name,
    )


def test_goldens_match_python_reference() -> None:
    cases = _golden_cases()
    assert len(cases) >= 38
    for case in cases:
        case_dir = FIXTURE_ROOT / case["testcase"]
        manifest = json.loads((case_dir / "testcase.json").read_text(encoding="utf-8"))
        values = {
            item["value_id"]: codec.read(case_dir / item["payload"])
            for item in manifest["quantization_parameters"]
        }
        _assert_input_bits(
            case["name"], case_dir, manifest, values, case["input"], case["bits"]
        )
        for extra in case.get("extra_inputs", []):
            _assert_input_bits(
                case["name"],
                case_dir,
                manifest,
                values,
                extra["input"],
                extra["bits"],
            )

        reference = codec.read(case_dir / "reference" / "y.irtensor")
        assert reference.dtype == "float32"
        assert [
            int(bits)
            for bits in np.ascontiguousarray(reference.data).reshape(-1).view(np.uint32)
        ] == [int(bits, 16) for bits in case["bits"]], case["name"]


def _case_manifest(case: dict) -> dict:
    case_dir = FIXTURE_ROOT / case["testcase"]
    return json.loads((case_dir / "testcase.json").read_text(encoding="utf-8"))


def _input_descriptor(manifest: dict) -> dict:
    return manifest["inputs"][0]["quantization"]


def test_scaled_fp8_golden_coverage() -> None:
    cases = _golden_cases()
    scaled = [
        case for case in cases if case["scheme"] in SCALED_FP8_SCHEMES
    ]
    observed = {(case["scheme"], case["granularity"]) for case in scaled}
    for scheme in SCALED_FP8_SCHEMES:
        for granularity in SCALED_FP8_GRANULARITIES:
            assert (scheme, granularity) in observed, (scheme, granularity)

    block_shapes: dict[
        tuple[str, tuple[int, int]], tuple[tuple[int, ...], tuple[int, ...]]
    ] = {}
    rounding_pairs: set[tuple[str, str]] = set()
    for case in scaled:
        manifest = _case_manifest(case)
        descriptor = _input_descriptor(manifest)
        rounding_pairs.add((descriptor["rounding"], descriptor["saturation"]))
        if case["granularity"] != "per_block":
            continue
        block_shape = tuple(descriptor["block_shape"])
        rows, cols = case["shape"]
        expected_scale_shape = (
            (rows + block_shape[0] - 1) // block_shape[0],
            (cols + block_shape[1] - 1) // block_shape[1],
        )
        scale = next(
            item
            for item in manifest["quantization_parameters"]
            if item["value_id"] == descriptor["scale_value_id"]
        )
        assert tuple(scale["shape"]) == expected_scale_shape, case["name"]
        if block_shape in ((1, 128), (128, 128)):
            block_shapes[(case["scheme"], block_shape)] = (
                tuple(case["shape"]),
                expected_scale_shape,
            )

    for scheme in SCALED_FP8_SCHEMES:
        for block_shape in ((1, 128), (128, 128)):
            assert (scheme, block_shape) in block_shapes, (scheme, block_shape)
            shape, scale_shape = block_shapes[(scheme, block_shape)]
            assert any(
                dim % block != 0 for dim, block in zip(shape, block_shape)
            ), (scheme, block_shape, shape)
            assert scale_shape == tuple(
                (dim + block - 1) // block
                for dim, block in zip(shape, block_shape)
            )
    assert rounding_pairs == {("nearest_even", "clamp"), ("none", "none")}


def test_mlx_affine_golden_coverage() -> None:
    cases = _golden_cases()
    schemes: set[str] = set()
    group_sizes: set[int] = set()
    scale_dtypes: set[str] = set()
    bias_dtypes: set[str] = set()
    cross: dict[str, set[tuple[str, str]]] = {scheme: set() for scheme in MLX_AFFINE_SCHEMES}
    for case in cases:
        manifest = _case_manifest(case)
        descriptor = _input_descriptor(manifest)
        if case["scheme"] not in MLX_AFFINE_SCHEMES:
            assert "bias_value_id" not in descriptor, case["name"]
            continue
        assert descriptor["scheme"] == case["scheme"]
        assert descriptor["storage_dtype"] == MLX_AFFINE_STORAGE[case["scheme"]]
        assert descriptor["granularity"] == "per_group"
        assert descriptor["zero_point_value_id"] is None
        assert isinstance(descriptor["bias_value_id"], int)
        assert descriptor["bias_value_id"] != descriptor["scale_value_id"]
        assert "block_shape" not in descriptor
        assert "codebook_value_id" not in descriptor
        group_size = descriptor["group_size"]
        assert group_size in MLX_GROUP_SIZES
        axis = descriptor["axis"]
        assert axis == 1
        logical_shape = descriptor["logical_shape"]
        assert logical_shape[axis] % group_size == 0
        expected_parameter_shape = list(logical_shape)
        expected_parameter_shape[axis] //= group_size
        parameters = {
            item["value_id"]: item for item in manifest["quantization_parameters"]
        }
        scale = parameters[descriptor["scale_value_id"]]
        bias = parameters[descriptor["bias_value_id"]]
        assert scale["dtype"] in MLX_PARAMETER_DTYPES, case["name"]
        assert bias["dtype"] in MLX_PARAMETER_DTYPES, case["name"]
        assert scale["shape"] == expected_parameter_shape, case["name"]
        assert bias["shape"] == expected_parameter_shape, case["name"]
        schemes.add(case["scheme"])
        group_sizes.add(group_size)
        scale_dtypes.add(scale["dtype"])
        bias_dtypes.add(bias["dtype"])
        if group_size == 64:
            cross[case["scheme"]].add((scale["dtype"], bias["dtype"]))
    assert schemes == set(MLX_AFFINE_SCHEMES)
    assert group_sizes == set(MLX_GROUP_SIZES)
    assert scale_dtypes == set(MLX_PARAMETER_DTYPES)
    assert bias_dtypes == set(MLX_PARAMETER_DTYPES)
    expected_cross = {
        (scale, bias)
        for scale in MLX_PARAMETER_DTYPES
        for bias in MLX_PARAMETER_DTYPES
    }
    for scheme in MLX_AFFINE_SCHEMES:
        assert cross[scheme] == expected_cross, scheme


def test_mlx_microscaling_golden_coverage() -> None:
    cases = _golden_cases()
    by_scheme: dict[str, list[tuple[dict, dict, dict]]] = {
        scheme: [] for scheme in MLX_MICROSCALING_SCHEMES
    }
    for case in cases:
        if case["scheme"] not in MLX_MICROSCALING_SCHEMES:
            continue
        manifest = _case_manifest(case)
        descriptor = _input_descriptor(manifest)
        assert descriptor["scheme"] == case["scheme"]
        assert descriptor["storage_dtype"] == MLX_MICROSCALING_STORAGE[case["scheme"]]
        assert descriptor["granularity"] == "per_group"
        assert descriptor["zero_point_value_id"] is None
        assert "bias_value_id" not in descriptor
        assert descriptor["group_size"] == MLX_MICROSCALING_GROUP[case["scheme"]]
        assert descriptor["axis"] == 1
        assert "codebook_value_id" not in descriptor
        assert "block_shape" not in descriptor
        parameters = {
            item["value_id"]: item
            for item in manifest["quantization_parameters"]
        }
        scale = parameters[descriptor["scale_value_id"]]
        assert scale["dtype"] == MLX_MICROSCALING_SCALE_DTYPE[case["scheme"]]
        expected_scale_shape = list(descriptor["logical_shape"])
        expected_scale_shape[1] //= descriptor["group_size"]
        assert scale["shape"] == expected_scale_shape
        global_id = descriptor.get("global_scale_value_id")
        if case["scheme"] == "mlx-nvfp4/v1":
            if global_id is not None:
                global_parameter = parameters[global_id]
                assert global_parameter["dtype"] == "float32"
                assert global_parameter["shape"] == []
        else:
            assert global_id is None
        by_scheme[case["scheme"]].append((case, descriptor, scale))

    assert all(by_scheme.values())
    for scheme in ("mlx-mxfp4/v1", "mlx-mxfp8/v1"):
        scale_bytes: set[int] = set()
        for case, _descriptor, scale in by_scheme[scheme]:
            view = codec.read(
                FIXTURE_ROOT
                / case["testcase"]
                / f"quantization_parameters/v{scale['value_id']}.irtensor"
            )
            scale_bytes.update(
                int(value) for value in np.asarray(view.data).reshape(-1)
            )
        assert {0, 1, 127, 254} <= scale_bytes, scheme

    mxfp4_case = by_scheme["mlx-mxfp4/v1"][0][0]
    mxfp4_codes = codec.read(
        FIXTURE_ROOT / mxfp4_case["testcase"] / "inputs/weight.irtensor"
    ).data
    assert {int(value) for value in np.asarray(mxfp4_codes).reshape(-1)} == set(
        range(16)
    )

    mxfp8_case = by_scheme["mlx-mxfp8/v1"][0][0]
    mxfp8_codes = codec.read(
        FIXTURE_ROOT / mxfp8_case["testcase"] / "inputs/weight.irtensor"
    ).data
    assert {0x00, 0x80, 0x01, 0x7E, 0xFE, 0x7D, 0xFD} <= {
        int(value) for value in np.asarray(mxfp8_codes).reshape(-1)
    }

    nvfp4_globals: list[float] = []
    has_no_global = False
    for case, descriptor, _scale in by_scheme["mlx-nvfp4/v1"]:
        global_id = descriptor.get("global_scale_value_id")
        if global_id is None:
            has_no_global = True
            continue
        global_view = codec.read(
            FIXTURE_ROOT
            / case["testcase"]
            / f"quantization_parameters/v{global_id}.irtensor"
        )
        nvfp4_globals.append(float(np.asarray(global_view.data).reshape(())))
    assert has_no_global
    assert any(value > 0.0 for value in nvfp4_globals)
    assert any(value < 0.0 for value in nvfp4_globals)
    assert any(value == 0.0 for value in nvfp4_globals)


def test_scaled_fp8_block_shape_wire_validation() -> None:
    base = QuantizationSpec(
        logical_shape=(2, 3),
        scheme="scaled-fp8-e5m2/v1",
        storage_dtype="float8_e5m2",
        scale_value_id=10,
        granularity="per_block",
        rounding="none",
        saturation="none",
    )
    document = base.to_dict()
    assert document["block_shape"] == [1, 3]
    omitted = dict(document)
    omitted.pop("block_shape")
    assert QuantizationSpec.from_dict(omitted) == base
    assert QuantizationSpec.from_dict({**omitted, "block_shape": None}) == base
    for block in (
        [], [1], [1, 2, 3], [0, 2], [-1, 2], [True, 2], [1.5, 2],
        [1, None], "1,2", {"bm": 1, "bn": 2},
    ):
        with pytest.raises(QuantizationError):
            QuantizationSpec.from_dict({**document, "block_shape": block})

    per_tensor = QuantizationSpec(
        logical_shape=(2, 3),
        scheme="scaled-fp8-e4m3fn/v1",
        storage_dtype="float8_e4m3fn",
        scale_value_id=10,
        granularity="per_tensor",
        rounding="nearest_even",
        saturation="clamp",
    ).to_dict()
    assert "block_shape" not in per_tensor
    assert QuantizationSpec.from_dict({**per_tensor, "block_shape": None})
    with pytest.raises(QuantizationError):
        QuantizationSpec.from_dict({**per_tensor, "block_shape": [1, 128]})


def test_scaled_fp8_unknown_scheme_rejected() -> None:
    document = QuantizationSpec(
        logical_shape=(2, 3),
        scheme="scaled-fp8-e4m3fn/v1",
        storage_dtype="float8_e4m3fn",
        scale_value_id=10,
    ).to_dict()
    for scheme in ("scaled-fp8-e4m3/v1", "scaled-fp8-e5m2/v2", "unknown/v1"):
        with pytest.raises(QuantizationError, match="unsupported scheme"):
            QuantizationSpec.from_dict({**document, "scheme": scheme})


def _tensor(array: np.ndarray, dtype: str) -> object:
    return codec.decode(
        codec.encode(
            dtype=dtype,
            shape=array.shape,
            stride=codec.contiguous_stride(array.shape),
            payload=np.ascontiguousarray(array).tobytes(),
        )
    )


def test_scaled_fp8_nonfinite_decode_rejected() -> None:
    scale = _tensor(np.ones((), dtype=np.float32), "float32")
    for scheme, storage, codes in (
        ("scaled-fp8-e4m3fn/v1", "float8_e4m3fn", (0x7F, 0xFF)),
        ("scaled-fp8-e5m2/v1", "float8_e5m2", (0x7C, 0x7D, 0xFC, 0xFD)),
    ):
        spec = QuantizationSpec(
            logical_shape=(1,),
            scheme=scheme,
            storage_dtype=storage,
            scale_value_id=10,
            rounding="none",
            saturation="none",
        )
        for code in codes:
            raw = _tensor(np.asarray([code], dtype=np.uint8), storage)
            with pytest.raises(QuantizationError, match="finite"):
                dequantize(raw, spec, values={10: scale})


def test_scaled_fp8_malformed_scale_shape_rejected(tmp_path: Path) -> None:
    spec = QuantizationSpec(
        logical_shape=(2, 3),
        scheme="scaled-fp8-e5m2/v1",
        storage_dtype="float8_e5m2",
        scale_value_id=10,
        granularity="per_block",
        block_shape=(1, 2),
        rounding="none",
        saturation="none",
    )
    raw = _tensor(np.zeros((2, 3), dtype=np.uint8), "float8_e5m2")
    wrong_scale = _tensor(np.ones((3,), dtype=np.float32), "float32")
    with pytest.raises(QuantizationError, match="scale"):
        dequantize(raw, spec, values={10: wrong_scale})

    # A committed fixture mutated to carry a malformed scale shape must fail
    # standalone testcase validation rather than silently load.
    case_name = "scaled-fp8-e5m2-per-block-default-shape"
    case_dir = FIXTURE_ROOT / "cases" / case_name
    mutated = tmp_path / case_name
    shutil.copytree(case_dir, mutated)
    manifest = json.loads((mutated / "testcase.json").read_text(encoding="utf-8"))
    descriptor = _input_descriptor(manifest)
    assert descriptor["block_shape"] == [1, 3]
    for entry in manifest["quantization_parameters"]:
        if entry["value_id"] == descriptor["scale_value_id"]:
            entry["shape"] = [3]
    for record in manifest["values"]:
        if record["id"] == descriptor["scale_value_id"]:
            record["shape"] = [3]
    (mutated / "testcase.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    result = validate_testcase(mutated)
    assert not result.valid
    assert any(issue.code == "quantization_invalid" for issue in result.errors)


def test_scaled_fp8_malformed_fixture_block_shape_rejected(tmp_path: Path) -> None:
    case_name = "scaled-fp8-e5m2-per-block-default-shape"
    mutated = tmp_path / case_name
    shutil.copytree(FIXTURE_ROOT / "cases" / case_name, mutated)
    manifest = json.loads((mutated / "testcase.json").read_text(encoding="utf-8"))
    for entry in manifest["inputs"]:
        if "quantization" in entry:
            entry["quantization"]["block_shape"] = [1]
    for record in manifest["values"]:
        if "quantization" in record:
            record["quantization"]["block_shape"] = [1]
    (mutated / "testcase.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    result = validate_testcase(mutated)
    assert not result.valid
    assert any(issue.code == "quantization_invalid" for issue in result.errors)


def test_generated_testcases_pass_standalone_validation() -> None:
    for case in _golden_cases():
        result = validate_testcase(FIXTURE_ROOT / case["testcase"])
        assert result.valid, (case["name"], [issue.to_dict() for issue in result.errors])
        assert result.reproducible, case["name"]


def _existing_selftest() -> Path | None:
    override = os.environ.get("INFERREF_CPP_QUANTIZATION_SELFTEST")
    if override:
        return Path(override)
    sources = [
        *sorted((REPO_ROOT / "cpp" / "include" / "inferref").glob("*.hpp")),
        REPO_ROOT / "cpp" / "examples" / "quantization_selftest" / "main.cpp",
    ]
    newest_source = max(
        (path.stat().st_mtime for path in sources if path.is_file()),
        default=0.0,
    )
    for build in sorted(REPO_ROOT.glob("cpp/build*")):
        for candidate in (
            build / "inferref_quantization_selftest.exe",
            build / "inferref_quantization_selftest",
            build / "Release" / "inferref_quantization_selftest.exe",
            build / "Release" / "inferref_quantization_selftest",
        ):
            if candidate.is_file() and candidate.stat().st_mtime >= newest_source:
                return candidate
    return None


def _build_selftest(tmp_path: Path) -> Path | None:
    """Build only the quantization self-test; returns None without a toolchain."""

    cmake = shutil.which("cmake")
    if not cmake:
        return None
    build_dir = tmp_path / "cpp-build"
    configure = subprocess.run(
        [
            cmake,
            "-S",
            str(REPO_ROOT / "cpp"),
            "-B",
            str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if configure.returncode != 0:
        return None
    build = subprocess.run(
        [
            cmake,
            "--build",
            str(build_dir),
            "--config",
            "Release",
            "--target",
            "inferref_quantization_selftest",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if build.returncode != 0:
        return None
    for candidate in (
        build_dir / "inferref_quantization_selftest.exe",
        build_dir / "inferref_quantization_selftest",
        build_dir / "Release" / "inferref_quantization_selftest.exe",
        build_dir / "Release" / "inferref_quantization_selftest",
    ):
        if candidate.is_file():
            return candidate
    return None


def test_cpp_selftest_matches_python_goldens(tmp_path: Path) -> None:
    """Bit-for-bit float32 agreement between the Python goldens and C++."""

    selftest = _existing_selftest() or _build_selftest(tmp_path)
    if selftest is None:
        pytest.skip("no C++ toolchain or existing quantization self-test binary")

    result = subprocess.run(
        [str(selftest), str(FIXTURE_ROOT)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        pytest.fail(
            "C++ quantization self-test disagreed with the Python goldens\n"
            f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )
