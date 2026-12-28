from __future__ import annotations

import builtins
import json

from inferref.cli.main import EXIT_FAIL, EXIT_OK, main
from inferref.doctor import DOCTOR_FORMAT, DOCTOR_FORMAT_VERSION, run_doctor


def test_doctor_envelope_is_stable() -> None:
    report = run_doctor()
    assert report["format"] == DOCTOR_FORMAT
    assert report["format_version"] == DOCTOR_FORMAT_VERSION
    assert report["status"] in {"pass", "warn"}
    assert {item["id"] for item in report["checks"]} >= {
        "runtime.python",
        "runtime.inferref",
        "runtime.numpy",
        "comparator.registry",
    }
    assert "comparators" in report


def test_doctor_cli_json(capsys) -> None:
    assert main(["doctor", "--json"]) == EXIT_OK
    report = json.loads(capsys.readouterr().out)
    assert report["format"] == DOCTOR_FORMAT


def test_doctor_cpu_is_required_and_smoked_when_torch_is_present() -> None:
    report = run_doctor("cpu", frontend="pytorch")
    torch_check = next(
        item for item in report["checks"] if item["id"] == "frontend.torch"
    )
    if torch_check["status"] == "pass":
        smoke = next(
            item for item in report["checks"] if item["id"] == "device.cpu.smoke"
        )
        assert smoke["status"] == "pass"
        assert report["status"] != "fail"
    else:
        assert report["status"] == "fail"


def test_explicit_cpu_fails_when_torch_is_missing(monkeypatch) -> None:
    real_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("blocked for doctor contract test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    report = run_doctor("cpu", frontend="pytorch")
    assert report["status"] == "fail"
    check = next(item for item in report["checks"] if item["id"] == "frontend.torch")
    assert check["status"] == "fail"


def test_invalid_device_returns_structured_failure(capsys) -> None:
    assert main(["doctor", "--device", "banana", "--json"]) != EXIT_OK
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "fail"
    check = next(item for item in report["checks"] if item["id"] == "device.request")
    assert "banana" in check["message"]


def test_doctor_only_loads_plugins_when_explicitly_requested(monkeypatch) -> None:
    calls = []
    comp_calls = []

    def descriptors(*, load=False):
        calls.append(load)
        return []

    def comp_statuses(*, load=False):
        comp_calls.append(load)
        return []

    monkeypatch.setattr("inferref.semantic.registry.plugin_descriptors", descriptors)
    monkeypatch.setattr("inferref.comparators.comparator_plugin_statuses", comp_statuses)
    run_doctor()
    run_doctor(verify_plugins=True)
    assert calls == [False, True]
    assert comp_calls == [False, True]


def test_doctor_hardware_details_and_device_names(capsys) -> None:
    report = run_doctor("cpu")
    cpu_check = next((item for item in report["checks"] if item["id"] == "device.cpu.availability"), None)
    if cpu_check is not None and cpu_check["status"] == "pass":
        assert "CPU" in cpu_check["message"]
        assert "device_names" in cpu_check["details"]
        assert "devices" in cpu_check["details"]

    assert main(["doctor"]) == EXIT_OK
    text_out = capsys.readouterr().out
    assert "InferRef doctor:" in text_out


# -- 0.14 frontend diagnostics ---------------------------------------------


class _FakeMlxArray:
    def __init__(self, values) -> None:
        self._values = values

    def __mul__(self, other):
        return _FakeMlxArray([value * other for value in self._values])

    def __add__(self, other):
        return _FakeMlxArray([value + other for value in self._values])

    def __array__(self, dtype=None, copy=None):
        import numpy as np

        return np.asarray(self._values, dtype=dtype)


class _FakeMx:
    __version__ = "9.9.9"
    float32 = "float32"

    def array(self, values, dtype=None):
        return _FakeMlxArray(list(values))

    def eval(self, *arrays):
        return None

    def default_device(self):
        return "cpu:0"


def _fake_mlx_state(
    *,
    installed: bool = True,
    version: str | None = "9.9.9",
    backend: str | None = "cpu",
    backend_ok: bool = True,
    mlx_lm_version: str | None = None,
    mlx_lm_import_ok: bool = False,
    mlx_lm_error: str | None = None,
    error: str | None = None,
    mx: object | None = None,
) -> dict:
    return {
        "installed": installed,
        "version": version,
        "backend": backend,
        "backend_ok": backend_ok,
        "mlx_lm_version": mlx_lm_version,
        "mlx_lm_import_ok": mlx_lm_import_ok,
        "mlx_lm_error": mlx_lm_error,
        "error": error,
        "_mx": mx if mx is not None else (_FakeMx() if installed and backend_ok else None),
    }


_CAPABILITY_KEYS = {
    "affine_bits",
    "mxfp4",
    "mxfp8",
    "nvfp4",
    "nvfp4_global_scale_matmul",
}
_AFFINE_BITS = [2, 3, 4, 5, 6, 8]


class _SupportedGlobalScaleMx(_FakeMx):
    def quantized_matmul(
        self,
        x,
        w,
        scales,
        biases=None,
        transpose=True,
        group_size=None,
        bits=None,
        mode="affine",
        global_scale=None,
    ):
        return x

    def dequantize(
        self,
        w,
        scales,
        biases=None,
        group_size=None,
        bits=None,
        mode="affine",
        global_scale=None,
        dtype=None,
    ):
        return w


class _LegacyGlobalScaleMx(_FakeMx):
    def quantized_matmul(
        self,
        x,
        w,
        scales,
        biases=None,
        transpose=True,
        group_size=None,
        bits=None,
        mode="affine",
    ):
        return x

    def dequantize(
        self,
        w,
        scales,
        biases=None,
        group_size=None,
        bits=None,
        mode="affine",
        dtype=None,
    ):
        return w


class _ExplodingCapabilityMx(_FakeMx):
    def quantize(self, *args, **kwargs):
        raise RuntimeError("MLX backend unavailable")

    def quantized_matmul(self, *args, **kwargs):
        raise RuntimeError("MLX backend unavailable")

    def dequantize(self, *args, **kwargs):
        raise RuntimeError("MLX backend unavailable")


def _assert_capabilities_schema(capabilities: dict) -> None:
    assert set(capabilities) == _CAPABILITY_KEYS
    assert capabilities["affine_bits"] == _AFFINE_BITS
    for key in _CAPABILITY_KEYS - {"affine_bits"}:
        assert isinstance(capabilities[key], bool)
    json.dumps(capabilities)


def _patch_torch_missing(monkeypatch) -> None:
    monkeypatch.setattr(
        "inferref.doctor._probe_torch", lambda: (None, "No module named 'torch'")
    )


def test_doctor_frontends_section_is_additive(monkeypatch) -> None:
    monkeypatch.setattr(
        "inferref.doctor._probe_mlx", lambda: _fake_mlx_state()
    )
    report = run_doctor()
    assert report["format"] == DOCTOR_FORMAT
    assert report["format_version"] == DOCTOR_FORMAT_VERSION
    frontends = report["frontends"]
    assert set(frontends) == {"pytorch", "mlx"}
    assert set(frontends["pytorch"]) == {"installed", "version"}
    assert set(frontends["mlx"]) == {
        "installed",
        "version",
        "backend",
        "backend_ok",
        "mlx_lm_version",
        "capabilities",
    }
    assert frontends["mlx"]["installed"] is True
    assert frontends["mlx"]["version"] == "9.9.9"
    assert frontends["mlx"]["backend"] == "cpu"
    assert frontends["mlx"]["backend_ok"] is True
    assert frontends["mlx"]["mlx_lm_version"] is None
    _assert_capabilities_schema(frontends["mlx"]["capabilities"])
    assert frontends["mlx"]["capabilities"] == {
        "affine_bits": _AFFINE_BITS,
        "mxfp4": False,
        "mxfp8": False,
        "nvfp4": False,
        "nvfp4_global_scale_matmul": False,
    }
    assert {item["id"] for item in report["checks"]} >= {
        "frontend.mlx",
        "device.mlx.cpu.smoke",
        "comparator.registry",
    }


def test_doctor_auto_reports_mlx_working(monkeypatch) -> None:
    monkeypatch.setattr(
        "inferref.doctor._probe_mlx", lambda: _fake_mlx_state()
    )
    report = run_doctor(frontend="auto")
    mlx_check = next(
        item for item in report["checks"] if item["id"] == "frontend.mlx"
    )
    assert mlx_check["status"] == "pass"
    assert "MLX 9.9.9 (cpu)" in mlx_check["message"]
    smoke = next(
        item for item in report["checks"] if item["id"] == "device.mlx.cpu.smoke"
    )
    assert smoke["status"] == "pass"


def test_doctor_explicit_mlx_fails_when_missing(monkeypatch) -> None:
    monkeypatch.setattr(
        "inferref.doctor._probe_mlx",
        lambda: _fake_mlx_state(
            installed=False,
            version=None,
            backend=None,
            backend_ok=False,
            error="ModuleNotFoundError: No module named 'mlx'",
        ),
    )
    report = run_doctor(frontend="mlx")
    assert report["status"] == "fail"
    mlx_check = next(
        item for item in report["checks"] if item["id"] == "frontend.mlx"
    )
    assert mlx_check["status"] == "fail"
    assert "inferref[mlx]" in mlx_check["remediation"]
    capabilities = report["frontends"]["mlx"]["capabilities"]
    _assert_capabilities_schema(capabilities)
    assert capabilities == {
        "affine_bits": _AFFINE_BITS,
        "mxfp4": False,
        "mxfp8": False,
        "nvfp4": False,
        "nvfp4_global_scale_matmul": False,
    }

    auto = run_doctor(frontend="auto")
    auto_check = next(
        item for item in auto["checks"] if item["id"] == "frontend.mlx"
    )
    assert auto_check["status"] == "warn"


def test_doctor_mlx_wrapper_without_backend_is_reported(monkeypatch) -> None:
    state = _fake_mlx_state(
        installed=True,
        version="0.33.0",
        backend=None,
        backend_ok=False,
        error="ImportError: DLL load failed while importing core",
    )
    monkeypatch.setattr("inferref.doctor._probe_mlx", lambda: state)
    explicit = run_doctor(frontend="mlx")
    assert explicit["status"] == "fail"
    mlx_check = next(
        item for item in explicit["checks"] if item["id"] == "frontend.mlx"
    )
    assert mlx_check["status"] == "fail"
    assert "backend is unavailable" in mlx_check["message"]
    assert explicit["frontends"]["mlx"]["installed"] is True
    assert explicit["frontends"]["mlx"]["backend"] is None
    assert explicit["frontends"]["mlx"]["backend_ok"] is False
    capabilities = explicit["frontends"]["mlx"]["capabilities"]
    _assert_capabilities_schema(capabilities)
    assert capabilities == {
        "affine_bits": _AFFINE_BITS,
        "mxfp4": False,
        "mxfp8": False,
        "nvfp4": False,
        "nvfp4_global_scale_matmul": False,
    }

    auto = run_doctor(frontend="auto")
    auto_check = next(
        item for item in auto["checks"] if item["id"] == "frontend.mlx"
    )
    assert auto_check["status"] == "warn"


def test_doctor_mlx_capabilities_report_supported_global_scale(monkeypatch) -> None:
    state = _fake_mlx_state(mx=_SupportedGlobalScaleMx())
    monkeypatch.setattr("inferref.doctor._probe_mlx", lambda: state)
    report = run_doctor(frontend="mlx")
    capabilities = report["frontends"]["mlx"]["capabilities"]
    _assert_capabilities_schema(capabilities)
    assert capabilities["nvfp4_global_scale_matmul"] is True


def test_doctor_mlx_capabilities_report_unsupported_global_scale(monkeypatch) -> None:
    state = _fake_mlx_state(mx=_LegacyGlobalScaleMx())
    monkeypatch.setattr("inferref.doctor._probe_mlx", lambda: state)
    report = run_doctor(frontend="mlx")
    capabilities = report["frontends"]["mlx"]["capabilities"]
    _assert_capabilities_schema(capabilities)
    assert capabilities["nvfp4_global_scale_matmul"] is False


def test_doctor_mlx_capabilities_probe_never_raises(monkeypatch) -> None:
    state = _fake_mlx_state(mx=_ExplodingCapabilityMx())
    monkeypatch.setattr("inferref.doctor._probe_mlx", lambda: state)
    report = run_doctor(frontend="mlx")
    capabilities = report["frontends"]["mlx"]["capabilities"]
    _assert_capabilities_schema(capabilities)
    assert capabilities["mxfp4"] is False
    assert capabilities["mxfp8"] is False
    assert capabilities["nvfp4"] is False
    assert capabilities["nvfp4_global_scale_matmul"] is False
    json.dumps(report)


def test_doctor_mlx_capabilities_detect_quantize_modes(monkeypatch) -> None:
    class _ModesMx(_SupportedGlobalScaleMx):
        def quantize(self, w, group_size=None, bits=None, mode="affine"):
            if mode not in ("affine", "mxfp4", "nvfp4"):
                raise ValueError(f"unsupported quantization mode {mode!r}")
            return w, w

    state = _fake_mlx_state(mx=_ModesMx())
    monkeypatch.setattr("inferref.doctor._probe_mlx", lambda: state)
    report = run_doctor(frontend="mlx")
    capabilities = report["frontends"]["mlx"]["capabilities"]
    _assert_capabilities_schema(capabilities)
    assert capabilities["mxfp4"] is True
    assert capabilities["mxfp8"] is False
    assert capabilities["nvfp4"] is True
    assert capabilities["nvfp4_global_scale_matmul"] is True


def test_doctor_mlx_lm_is_informational(monkeypatch) -> None:
    state = _fake_mlx_state(
        mlx_lm_version="0.32.2",
        mlx_lm_import_ok=False,
        mlx_lm_error="ModuleNotFoundError: No module named 'resource'",
    )
    monkeypatch.setattr("inferref.doctor._probe_mlx", lambda: state)
    report = run_doctor(frontend="mlx", device="cpu")
    mlx_lm_check = next(
        item for item in report["checks"] if item["id"] == "frontend.mlx_lm"
    )
    assert mlx_lm_check["status"] == "warn"
    assert "0.32.2" in mlx_lm_check["message"]
    assert report["frontends"]["mlx"]["mlx_lm_version"] == "0.32.2"
    assert report["status"] == "pass"


def test_doctor_metal_requires_mlx_and_is_rejected_for_pytorch(monkeypatch) -> None:
    _patch_torch_missing(monkeypatch)
    monkeypatch.setattr(
        "inferref.doctor._probe_mlx",
        lambda: _fake_mlx_state(
            installed=False,
            version=None,
            backend=None,
            backend_ok=False,
            error="ModuleNotFoundError: No module named 'mlx'",
        ),
    )
    auto = run_doctor("metal", frontend="auto")
    assert auto["status"] == "fail"
    assert all(item["id"] != "device.request" for item in auto["checks"])
    metal = next(
        item
        for item in auto["checks"]
        if item["id"] == "device.metal.availability"
    )
    assert metal["status"] == "fail"
    assert "MLX" in metal["message"]

    # Indexed metal is accepted by the device regex.
    indexed = run_doctor("metal:1", frontend="auto")
    assert all(item["id"] != "device.request" for item in indexed["checks"])

    pytorch = run_doctor("metal", frontend="pytorch")
    assert pytorch["status"] == "fail"
    torch_metal = next(
        item
        for item in pytorch["checks"]
        if item["id"] == "device.metal.availability"
    )
    assert torch_metal["status"] == "fail"
    assert "PyTorch" in torch_metal["message"]


def test_doctor_metal_works_with_mlx_metal_backend(monkeypatch) -> None:
    _patch_torch_missing(monkeypatch)
    state = _fake_mlx_state(backend="metal", backend_ok=True)
    state["_mx"].default_device = lambda: "gpu:0"
    monkeypatch.setattr("inferref.doctor._probe_mlx", lambda: state)
    report = run_doctor("metal", frontend="mlx")
    assert report["status"] == "pass"
    metal = next(
        item
        for item in report["checks"]
        if item["id"] == "device.metal.availability"
    )
    assert metal["status"] == "pass"
    smoke = next(
        item
        for item in report["checks"]
        if item["id"] == "device.mlx.metal.smoke"
    )
    assert smoke["status"] == "pass"


def test_doctor_metal_auto_passes_with_mlx_only(monkeypatch) -> None:
    _patch_torch_missing(monkeypatch)
    state = _fake_mlx_state(backend="metal", backend_ok=True)
    state["_mx"].default_device = lambda: "gpu:0"
    monkeypatch.setattr("inferref.doctor._probe_mlx", lambda: state)
    report = run_doctor("metal", frontend="auto")
    assert report["status"] == "pass"
    torch_check = next(
        item for item in report["checks"] if item["id"] == "frontend.torch"
    )
    assert torch_check["status"] == "warn"
    metal = next(
        item
        for item in report["checks"]
        if item["id"] == "device.metal.availability"
    )
    assert metal["status"] == "pass"


def test_normalise_mlx_gpu_backend_disambiguates_metal_and_cuda() -> None:
    from inferref.doctor import _normalise_mlx_backend

    class _Backend:
        def __init__(self, available: bool) -> None:
            self._available = available

        def is_available(self) -> bool:
            return self._available

    class _Mx:
        def __init__(self, metal: bool, cuda: bool) -> None:
            self.metal = _Backend(metal)
            self.cuda = _Backend(cuda)

    assert _normalise_mlx_backend("gpu", _Mx(True, False)) == "metal"
    assert _normalise_mlx_backend("gpu", _Mx(False, True)) == "cuda"


def test_doctor_auto_cpu_passes_with_mlx_only(monkeypatch) -> None:
    _patch_torch_missing(monkeypatch)
    monkeypatch.setattr(
        "inferref.doctor._probe_mlx", lambda: _fake_mlx_state()
    )
    report = run_doctor("cpu", frontend="auto")
    assert report["status"] == "pass"
    torch_check = next(
        item for item in report["checks"] if item["id"] == "frontend.torch"
    )
    assert torch_check["status"] == "warn"
    smoke = next(
        item for item in report["checks"] if item["id"] == "device.mlx.cpu.smoke"
    )
    assert smoke["status"] == "pass"


def test_doctor_all_requires_both_frontends(monkeypatch) -> None:
    _patch_torch_missing(monkeypatch)
    monkeypatch.setattr(
        "inferref.doctor._probe_mlx", lambda: _fake_mlx_state()
    )
    report = run_doctor(frontend="all")
    assert report["status"] == "fail"
    torch_check = next(
        item for item in report["checks"] if item["id"] == "frontend.torch"
    )
    mlx_check = next(
        item for item in report["checks"] if item["id"] == "frontend.mlx"
    )
    assert torch_check["status"] == "fail"
    assert mlx_check["status"] == "pass"


def test_doctor_pytorch_frontend_preserves_old_behavior(monkeypatch) -> None:
    monkeypatch.setattr(
        "inferref.doctor._probe_mlx",
        lambda: _fake_mlx_state(
            installed=False,
            version=None,
            backend=None,
            backend_ok=False,
            error="ModuleNotFoundError: No module named 'mlx'",
        ),
    )
    report = run_doctor(frontend="pytorch")
    assert all(item["id"] != "frontend.mlx" for item in report["checks"])
    assert all(item["id"] != "device.mlx.cpu.smoke" for item in report["checks"])
    assert report["frontends"]["mlx"]["installed"] is False


def test_doctor_cli_frontend_flag(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        "inferref.doctor._probe_mlx",
        lambda: _fake_mlx_state(
            installed=False,
            version=None,
            backend=None,
            backend_ok=False,
            error="ModuleNotFoundError: No module named 'mlx'",
        ),
    )
    assert main(["doctor", "--frontend", "mlx", "--json"]) != EXIT_OK
    report = json.loads(capsys.readouterr().out)
    assert report["requested_frontend"] == "mlx"
    assert report["status"] == "fail"
    mlx_check = next(
        item for item in report["checks"] if item["id"] == "frontend.mlx"
    )
    assert mlx_check["status"] == "fail"

    expected = (
        EXIT_OK if run_doctor(frontend="pytorch")["status"] != "fail" else EXIT_FAIL
    )
    assert main(["doctor", "--frontend", "pytorch", "--json"]) == expected
    report = json.loads(capsys.readouterr().out)
    assert report["requested_frontend"] == "pytorch"
    assert "frontends" in report
