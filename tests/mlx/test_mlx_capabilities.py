"""MLX capability probing and hierarchical global_scale gate coverage."""

from __future__ import annotations

import json

import numpy as np
import pytest

from inferref.doctor import run_doctor
from inferref.frontend.mlx.hierarchical import (
    HierarchicalTraceError,
    compile_mlx_step_trace,
)
from inferref.ir.validate import validate_package

pytestmark = pytest.mark.mlx

_CAPABILITY_KEYS = {
    "affine_bits",
    "mxfp4",
    "mxfp8",
    "nvfp4",
    "nvfp4_global_scale_matmul",
}


class _FakeArray:
    def __init__(self, data, dtype: str) -> None:
        self._data = np.asarray(data)
        self.dtype = dtype

    @property
    def shape(self) -> tuple[int, ...]:
        return self._data.shape

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self._data, dtype=dtype)


class _FakeMxBase:
    __version__ = "0.0-fake"
    float32 = "float32"
    uint32 = "uint32"
    uint8 = "uint8"

    def eval(self, *arrays) -> None:
        return None

    def default_device(self) -> str:
        return "cpu:0"

    def array(self, data, dtype=None):
        values = np.asarray(data, dtype=dtype)
        return _FakeArray(values, str(values.dtype))


class _SupportedFakeMx(_FakeMxBase):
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


class _LegacyFakeMx(_FakeMxBase):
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


class _MatmulLegacyFakeMx(_FakeMxBase):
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
        global_scale=None,
        dtype=None,
    ):
        return w


class _FakeModule:
    def __init__(self) -> None:
        self._children: dict[str, object] = {}

    def register(self, name: str, module):
        self._children[name] = module
        setattr(self, name, module)
        return module

    def named_modules(self):
        out = [("", self)]
        for name, child in self._children.items():
            for path, module in child.named_modules():
                out.append((f"{name}.{path}" if path else name, module))
        return out


class _FakeQuantizedLinear(_FakeModule):
    def __init__(
        self,
        *,
        mode: str,
        bits: int,
        group_size: int,
        global_scale: float | None,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.bits = bits
        self.group_size = group_size
        out_features, in_features = 4, 64
        packed_columns = (in_features * bits) // 32
        self.weight = _FakeArray(
            np.zeros((out_features, packed_columns), dtype=np.uint32), "uint32"
        )
        scale_byte = 0x38 if mode == "nvfp4" else 0x7F
        self.scales = _FakeArray(
            np.full(
                (out_features, in_features // group_size),
                scale_byte,
                dtype=np.uint8,
            ),
            "uint8",
        )
        self.biases = None
        if global_scale is not None:
            self.global_scale = _FakeArray(
                np.asarray(global_scale, dtype=np.float32), "float32"
            )

    def __call__(self, x):
        return _FakeArray(np.zeros((2, 4), dtype=np.float32), "float32")


class _Model(_FakeModule):
    def __init__(
        self,
        *,
        mode: str,
        bits: int,
        group_size: int,
        global_scale: float | None = None,
    ) -> None:
        super().__init__()
        self.proj = self.register(
            "proj",
            _FakeQuantizedLinear(
                mode=mode,
                bits=bits,
                group_size=group_size,
                global_scale=global_scale,
            ),
        )

    def __call__(self, x):
        return self.proj(x)


def _compile_fake(tmp_path, mx, *, mode: str, bits: int, group_size: int, global_scale=None):
    model = _Model(
        mode=mode,
        bits=bits,
        group_size=group_size,
        global_scale=global_scale,
    )
    x = _FakeArray(np.ones((2, 64), dtype=np.float32), "float32")
    return compile_mlx_step_trace(
        model,
        x,
        output_dir=tmp_path / "trace",
        step_id="prefill",
        model_name="fake-capability",
        seed=3,
        mx=mx,
    )


def test_real_mlx_doctor_capabilities_schema() -> None:
    mx = pytest.importorskip("mlx.core", reason="MLX integration test needs mlx")
    report = run_doctor(frontend="mlx")
    capabilities = report["frontends"]["mlx"]["capabilities"]
    assert set(capabilities) == _CAPABILITY_KEYS
    assert capabilities["affine_bits"] == [2, 3, 4, 5, 6, 8]
    for key in _CAPABILITY_KEYS - {"affine_bits"}:
        assert isinstance(capabilities[key], bool)
    assert capabilities["mxfp4"] is True
    assert capabilities["mxfp8"] is True
    assert capabilities["nvfp4"] is True
    docstring = getattr(mx.quantized_matmul, "__doc__", None) or ""
    first_line = next(
        (line.strip() for line in docstring.splitlines() if line.strip()), ""
    )
    if first_line.startswith("quantized_matmul("):
        assert capabilities["nvfp4_global_scale_matmul"] is (
            "global_scale" in first_line
        )
    json.dumps(report)


def test_doctor_matmul_legacy_build_false_but_hierarchical_captures(
    tmp_path,
) -> None:
    from inferref.doctor import (
        probe_mlx_capabilities,
        probe_mlx_nvfp4_global_scale_capture,
        probe_mlx_nvfp4_global_scale_matmul,
    )

    mx = _MatmulLegacyFakeMx()
    assert probe_mlx_capabilities(mx)["nvfp4_global_scale_matmul"] is False
    assert probe_mlx_nvfp4_global_scale_matmul(mx) is False
    assert probe_mlx_nvfp4_global_scale_capture(mx) is True
    package = _compile_fake(
        tmp_path,
        mx,
        mode="nvfp4",
        bits=4,
        group_size=16,
        global_scale=1.5,
    )
    assert validate_package(package, check_payloads=True) == []
    weight = next(
        value for value in package.graph.values if value.quantization is not None
    )
    assert weight.quantization.global_scale_value_id is not None


def test_hierarchical_nvfp4_global_scale_rejects_legacy_mlx_build(tmp_path) -> None:
    with pytest.raises(HierarchicalTraceError, match="global_scale") as excinfo:
        _compile_fake(
            tmp_path,
            _LegacyFakeMx(),
            mode="nvfp4",
            bits=4,
            group_size=16,
            global_scale=1.5,
        )
    message = str(excinfo.value)
    assert "0.33.0" in message
    assert "quantized_matmul" in message


def test_hierarchical_nvfp4_global_scale_accepts_supported_mlx_build(tmp_path) -> None:
    package = _compile_fake(
        tmp_path,
        _SupportedFakeMx(),
        mode="nvfp4",
        bits=4,
        group_size=16,
        global_scale=1.5,
    )
    assert validate_package(package, check_payloads=True) == []
    weight = next(
        value for value in package.graph.values if value.quantization is not None
    )
    assert weight.quantization.global_scale_value_id is not None


def test_hierarchical_nvfp4_global_scale_preserves_unknown_adapter(tmp_path) -> None:
    package = _compile_fake(
        tmp_path,
        _FakeMxBase(),
        mode="nvfp4",
        bits=4,
        group_size=16,
        global_scale=1.5,
    )
    assert validate_package(package, check_payloads=True) == []
    weight = next(
        value for value in package.graph.values if value.quantization is not None
    )
    assert weight.quantization.global_scale_value_id is not None


@pytest.mark.parametrize(
    "mode,bits,group_size",
    [("mxfp4", 4, 32), ("mxfp8", 8, 32)],
)
def test_hierarchical_microscaling_without_global_scale_unaffected_by_legacy_build(
    tmp_path, mode: str, bits: int, group_size: int
) -> None:
    package = _compile_fake(
        tmp_path,
        _LegacyFakeMx(),
        mode=mode,
        bits=bits,
        group_size=group_size,
    )
    assert validate_package(package, check_payloads=True) == []
    weight = next(
        value for value in package.graph.values if value.quantization is not None
    )
    assert weight.quantization.global_scale_value_id is None
