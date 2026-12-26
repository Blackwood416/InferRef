"""Real-MLX integration coverage for the optional MLX frontend (freeze §9).

Marked ``@pytest.mark.mlx`` and skipped cleanly when ``mlx.core`` is absent.
The env-gated Qwen3.5 test reads a local checkpoint only; it never downloads.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core", reason="MLX integration tests need real mlx")
nn = pytest.importorskip("mlx.nn", reason="MLX integration tests need mlx.nn")

from inferref.frontend.mlx import convert
from inferref.frontend.mlx.hierarchical import (
    HierarchicalTraceError,
    compile_mlx_step_trace,
)
from inferref.ir.validate import validate_package
from inferref.quantization.importers.mlx import (
    import_mlx_affine_weight,
    read_safetensors,
    unpack_mlx_uint32_weight,
)
from inferref.quantization.reference import (
    dequantize_mlx_affine,
    mlx_affine_linear_w2a16,
    mlx_affine_linear_w3a16,
    mlx_affine_linear_w4a16,
    mlx_affine_linear_w5a16,
    mlx_affine_linear_w6a16,
    mlx_affine_linear_w8a16,
)
from inferref.tensor import codec
from inferref.tensor.codec import contiguous_stride
from inferref.tensor.dtype_numpy import bfloat16_bytes_to_float32

pytestmark = pytest.mark.mlx

REPO_ROOT = Path(__file__).resolve().parents[2]
QWEN35_DEFAULT_MODEL_DIR = (
    REPO_ROOT / ".scratch" / "models" / "Qwen3.5-0.8B-4bit"
)

LINEAR_HELPERS = {
    2: mlx_affine_linear_w2a16,
    3: mlx_affine_linear_w3a16,
    4: mlx_affine_linear_w4a16,
    5: mlx_affine_linear_w5a16,
    6: mlx_affine_linear_w6a16,
    8: mlx_affine_linear_w8a16,
}


def _tensor_view(data: np.ndarray, dtype: str) -> codec.TensorView:
    contiguous = np.ascontiguousarray(data)
    return codec.TensorView(
        dtype=dtype,
        shape=contiguous.shape,
        stride=contiguous_stride(contiguous.shape),
        storage_offset=0,
        data=contiguous,
    )


def _to_float32(array: mx.array) -> np.ndarray:
    data, dtype = convert.to_numpy(array)
    if dtype == "bfloat16":
        return bfloat16_bytes_to_float32(data).reshape(data.shape)
    return data.astype(np.float32)


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
def test_quantized_linear_output_matches_reference_helper(bits: int) -> None:
    mx.random.seed(0)
    hidden = 128
    out_features = 4
    linear = nn.Linear(hidden, out_features, bias=False)
    linear.weight = mx.random.normal((out_features, hidden)).astype(mx.float16)
    quantized = nn.QuantizedLinear.from_linear(
        linear, group_size=64, bits=bits, mode="affine"
    )
    x = mx.random.normal((2, hidden)).astype(mx.float16)
    y = quantized(x)
    assert y.dtype == mx.float16

    weight_np, weight_dtype = convert.to_numpy(quantized.weight)
    scales_np, scales_dtype = convert.to_numpy(quantized.scales)
    biases_np, biases_dtype = convert.to_numpy(quantized.biases)
    x_np, x_dtype = convert.to_numpy(x)
    y_np, y_dtype = convert.to_numpy(y)
    assert (weight_dtype, scales_dtype, biases_dtype, x_dtype, y_dtype) == (
        "uint32",
        "float16",
        "float16",
        "float16",
        "float16",
    )

    imported = import_mlx_affine_weight(
        weight_np,
        scales_np,
        biases_np,
        bits=bits,
        group_size=64,
        scale_value_id=1,
        bias_value_id=2,
    )
    spec = imported.spec
    codes = imported.codes
    assert spec.scheme == f"mlx-affine-uint{bits}/v1"
    assert spec.logical_shape == (out_features, hidden)
    assert spec.parameter_shape == (out_features, hidden // 64)

    weight_view = _tensor_view(codes, spec.storage_dtype)
    values = {
        1: _tensor_view(scales_np, "float16"),
        2: _tensor_view(biases_np, "float16"),
    }
    helper = LINEAR_HELPERS[bits]
    reference = helper(x_np, weight_view, spec, values=values)
    assert reference.dtype == np.float16
    np.testing.assert_allclose(
        reference.astype(np.float32),
        y_np.astype(np.float32),
        rtol=1e-2,
        atol=2e-3,
    )

    dequantized = dequantize_mlx_affine(weight_view, spec, values=values)
    dequantized_mlx = mx.dequantize(
        quantized.weight,
        quantized.scales,
        quantized.biases,
        group_size=64,
        bits=bits,
        mode="affine",
    )
    np.testing.assert_allclose(
        dequantized,
        _to_float32(dequantized_mlx),
        rtol=2e-2,
        atol=2e-2,
    )


@pytest.mark.parametrize("bits", [4, 8])
def test_mx_quantize_import_dequantize_bit_exact(bits: int) -> None:
    mx.random.seed(1)
    source = mx.random.normal((4, 128)).astype(mx.float32)
    packed, scales, biases = mx.quantize(
        source, group_size=64, bits=bits, mode="affine"
    )
    expected = mx.dequantize(
        packed, scales, biases, group_size=64, bits=bits, mode="affine"
    )
    assert expected.dtype == mx.float32

    packed_np, packed_dtype = convert.to_numpy(packed)
    scales_np, scales_dtype = convert.to_numpy(scales)
    biases_np, biases_dtype = convert.to_numpy(biases)
    assert (packed_dtype, scales_dtype, biases_dtype) == (
        "uint32",
        "float32",
        "float32",
    )

    imported = import_mlx_affine_weight(
        packed_np,
        scales_np,
        biases_np,
        bits=bits,
        group_size=64,
        scale_value_id=1,
        bias_value_id=2,
    )
    spec = imported.spec
    codes = imported.codes
    assert codes.shape == (4, 128)
    assert spec.logical_shape == (4, 128)
    assert spec.parameter_shape == (4, 2)
    assert np.array_equal(codes, unpack_mlx_uint32_weight(packed_np, bits=bits))

    weight_view = _tensor_view(codes, spec.storage_dtype)
    values = {
        1: _tensor_view(scales_np, "float32"),
        2: _tensor_view(biases_np, "float32"),
    }
    dequantized = dequantize_mlx_affine(weight_view, spec, values=values)
    expected_np = np.array(expected, dtype=np.float32)
    assert np.array_equal(dequantized, expected_np)


@pytest.mark.parametrize("bits", [2, 3, 5, 6])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_mx_quantize_import_dequantize_bit_exact_non_power_of_two_bits(
    bits: int, group_size: int
) -> None:
    mx.random.seed(100 + bits * 10 + group_size)
    source = mx.random.normal((8, 128)).astype(mx.float32)
    packed, scales, biases = mx.quantize(
        source, group_size=group_size, bits=bits, mode="affine"
    )
    expected = mx.dequantize(
        packed, scales, biases, group_size=group_size, bits=bits, mode="affine"
    )
    assert expected.dtype == mx.float32

    packed_np, packed_dtype = convert.to_numpy(packed)
    scales_np, scales_dtype = convert.to_numpy(scales)
    biases_np, biases_dtype = convert.to_numpy(biases)
    assert (packed_dtype, scales_dtype, biases_dtype) == (
        "uint32",
        "float32",
        "float32",
    )
    assert packed_np.shape == (8, (128 * bits) // 32)

    imported = import_mlx_affine_weight(
        packed_np,
        scales_np,
        biases_np,
        bits=bits,
        group_size=group_size,
        scale_value_id=1,
        bias_value_id=2,
    )
    spec = imported.spec
    storage = {2: "uint2", 3: "uint8", 5: "uint8", 6: "uint8"}[bits]
    assert spec.scheme == f"mlx-affine-uint{bits}/v1"
    assert spec.storage_dtype == storage
    assert spec.logical_shape == (8, 128)
    assert spec.parameter_shape == (8, 128 // group_size)
    codes = imported.codes
    assert codes.shape == (8, 128)
    assert np.array_equal(codes, unpack_mlx_uint32_weight(packed_np, bits=bits))

    weight_view = _tensor_view(codes, storage)
    values = {
        1: _tensor_view(scales_np, "float32"),
        2: _tensor_view(biases_np, "float32"),
    }
    dequantized = dequantize_mlx_affine(weight_view, spec, values=values)
    expected_np = np.array(expected, dtype=np.float32)
    assert np.array_equal(dequantized, expected_np)


class _Block(nn.Module):
    def __init__(self, bits: int) -> None:
        super().__init__()
        self.input_layernorm = nn.RMSNorm(64)
        self.self_attn = _Attention(bits)
        self.mlp = _MLP()

    def __call__(self, x: mx.array) -> mx.array:
        hidden = self.input_layernorm(x)
        hidden = x + self.self_attn(hidden)
        return hidden + self.mlp(hidden)


class _Attention(nn.Module):
    def __init__(self, bits: int) -> None:
        super().__init__()
        self.q_proj = nn.QuantizedLinear(64, 64, group_size=64, bits=bits, bias=True)
        self.k_proj = nn.Linear(64, 64, bias=False)
        self.o_proj = nn.Linear(64, 64, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        query = self.q_proj(x)
        key = self.k_proj(x)
        return self.o_proj(query) + key


class _MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(64, 128, bias=False)
        self.down_proj = nn.Linear(128, 64, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(self.gate_proj(x))


class _TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = [_Block(bits=4), _Block(bits=8)]

    def __call__(self, x: mx.array) -> mx.array:
        for layer in self.layers:
            x = layer(x)
        return x


def test_compile_mlx_step_trace_on_real_mlx_module(tmp_path: Path) -> None:
    mx.random.seed(2)
    model = _TinyModel()
    original_call = type(model).__dict__["__call__"]
    x = mx.random.normal((2, 64)).astype(mx.float32)
    output_dir = tmp_path / "trace"
    package = compile_mlx_step_trace(
        model,
        x,
        output_dir=output_dir,
        step_id="prefill",
        model_name="tiny-mlx",
        seed=7,
    )
    assert type(model).__dict__["__call__"] is original_call
    assert validate_package(package, check_payloads=True) == []
    assert package.manifest.format_version == "1.0"
    assert package.manifest.frontend.name == "mlx"
    assert package.manifest.reference_framework.name == "mlx"
    assert package.manifest.reference_framework.version == mx.__version__
    assert package.manifest.capture.tensor_policy == "full"
    assert package.manifest.capture.source_mapping is False
    assert package.manifest.capture.module_mapping is True
    assert package.manifest.model.name == "tiny-mlx"
    assert package.manifest.determinism.seed == 7
    assert package.manifest.execution.device.split(":")[0] in {"cpu", "metal", "cuda"}

    names = [region.name for region in package.regions]
    assert "WholeModel@prefill" in names
    assert "TransformerBlock@layers.0" in names
    assert "Attention@layers.0.self_attn" in names
    assert "MLP@layers.0.mlp" in names
    assert "RMSNorm@layers.0.input_layernorm" in names
    assert "QuantizedLinear@layers.0.self_attn.q_proj" in names
    assert "Linear@layers.0.self_attn.k_proj" in names
    assert "QuantizedLinear@layers.1.self_attn.q_proj" in names

    quantized = [
        value for value in package.graph.values if value.quantization is not None
    ]
    assert len(quantized) == 2
    schemes = {value.quantization.scheme for value in quantized}
    assert schemes == {"mlx-affine-uint4/v1", "mlx-affine-uint8/v1"}
    for value in quantized:
        assert value.shape == (64, 64)
        assert value.dtype in ("uint4", "uint8")
        assert value.role == "parameter"
        assert value.qualified_name.endswith(".weight")
        spec = value.quantization
        assert spec.logical_shape == (64, 64)
        assert spec.granularity == "per_group"
        assert spec.axis == 1
        assert spec.group_size == 64
        assert package.graph.value(spec.scale_value_id).dtype == "float32"
        assert package.graph.value(spec.bias_value_id).dtype == "float32"

    output_id = package.graph.outputs[0].value.value_id
    output_value = package.graph.value(output_id)
    assert output_value.role == "output"
    output_view = codec.read(
        package.tensor_payload_path(output_value.capture.payload)
    )
    expected, expected_dtype = convert.to_numpy(model(x))
    assert output_view.dtype == expected_dtype
    assert np.allclose(output_view.as_float32(), expected.astype(np.float32))


@pytest.mark.parametrize("bits", [2, 3, 5, 6])
def test_compile_mlx_step_trace_quantized_linear_non_power_of_two_bits(
    tmp_path: Path, bits: int
) -> None:
    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.QuantizedLinear(
                128, 8, group_size=64, bits=bits, bias=False
            )

        def __call__(self, x: mx.array) -> mx.array:
            return self.proj(x)

    mx.random.seed(40 + bits)
    model = Model()
    x = mx.random.normal((2, 128)).astype(mx.float16)
    package = compile_mlx_step_trace(
        model,
        x,
        output_dir=tmp_path / f"bits-{bits}",
        step_id="prefill",
        model_name=f"q{bits}",
        seed=bits,
    )
    assert validate_package(package, check_payloads=True) == []
    quantized = [
        value for value in package.graph.values if value.quantization is not None
    ]
    assert len(quantized) == 1
    weight = quantized[0]
    spec = weight.quantization
    storage = {2: "uint2", 3: "uint8", 5: "uint8", 6: "uint8"}[bits]
    assert spec.scheme == f"mlx-affine-uint{bits}/v1"
    assert spec.storage_dtype == storage
    assert weight.dtype == storage
    assert weight.shape == (8, 128)
    assert spec.logical_shape == (8, 128)
    assert spec.parameter_shape == (8, 2)
    assert spec.group_size == 64
    scales_value = package.graph.value(spec.scale_value_id)
    biases_value = package.graph.value(spec.bias_value_id)
    assert scales_value.dtype == biases_value.dtype == "float32"
    weight_view = codec.read(package.tensor_payload_path(weight.capture.payload))
    scales_view = codec.read(
        package.tensor_payload_path(scales_value.capture.payload)
    )
    biases_view = codec.read(
        package.tensor_payload_path(biases_value.capture.payload)
    )
    dequantized = dequantize_mlx_affine(
        weight_view,
        spec,
        values={
            spec.scale_value_id: scales_view,
            spec.bias_value_id: biases_view,
        },
    )
    expected = _to_float32(
        mx.dequantize(
            model.proj.weight,
            model.proj.scales,
            model.proj.biases,
            group_size=64,
            bits=bits,
            mode="affine",
        )
    )
    assert np.array_equal(dequantized, expected)


class _PassThrough(nn.Module):
    def __call__(self, x: mx.array) -> mx.array:
        return x


class _QProjAttention(nn.Module):
    def __init__(self, q_proj: nn.Module) -> None:
        super().__init__()
        self.q_proj = q_proj

    def __call__(self, x: mx.array) -> mx.array:
        return self.q_proj(x)


class _QProjLayer(nn.Module):
    def __init__(self, q_proj: nn.Module) -> None:
        super().__init__()
        self.self_attn = _QProjAttention(q_proj)

    def __call__(self, x: mx.array) -> mx.array:
        return self.self_attn(x)


class _QwenQProjModel(nn.Module):
    def __init__(self, q_proj: nn.Module) -> None:
        super().__init__()
        self.layers = [
            _PassThrough(),
            _PassThrough(),
            _PassThrough(),
            _QProjLayer(q_proj),
        ]

    def __call__(self, x: mx.array) -> mx.array:
        return self.layers[3](x)


def test_qwen35_q_proj_region_trace_from_local_checkpoint(tmp_path: Path) -> None:
    model_dir = Path(
        os.environ.get("INFERREF_MLX_MODEL_DIR", str(QWEN35_DEFAULT_MODEL_DIR))
    )
    config_path = model_dir / "config.json"
    safetensors_path = model_dir / "model.safetensors"
    if not config_path.is_file() or not safetensors_path.is_file():
        pytest.skip(f"local Qwen3.5 checkpoint not found at {model_dir}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    quantization = config.get("quantization") or config.get("quantization_config")
    assert quantization is not None
    bits = quantization["bits"]
    group_size = quantization["group_size"]
    mode = quantization["mode"]
    assert (bits, group_size, mode) == (4, 64, "affine")

    prefix = "language_model.model.layers.3.self_attn.q_proj"
    tensors = read_safetensors(
        safetensors_path,
        names=[f"{prefix}.weight", f"{prefix}.scales", f"{prefix}.biases"],
    )
    weight_np = tensors[f"{prefix}.weight"]
    scales_bits = tensors[f"{prefix}.scales"]
    biases_bits = tensors[f"{prefix}.biases"]
    assert weight_np.dtype == np.dtype("uint32")
    assert scales_bits.dtype == np.dtype("uint16")
    assert biases_bits.dtype == np.dtype("uint16")

    weight_mx = mx.array(weight_np)
    scales_mx = mx.array(scales_bits).view(mx.bfloat16)
    biases_mx = mx.array(biases_bits).view(mx.bfloat16)
    in_features = int(weight_np.shape[-1]) * (32 // bits)
    out_features = int(weight_np.shape[0])
    q_proj = nn.QuantizedLinear(
        in_features, out_features, group_size=group_size, bits=bits, bias=False
    )
    q_proj.weight = weight_mx
    q_proj.scales = scales_mx
    q_proj.biases = biases_mx

    model = _QwenQProjModel(q_proj)
    mx.random.seed(3)
    x = mx.random.normal((1, in_features)).astype(mx.bfloat16)
    package = compile_mlx_step_trace(
        model,
        x,
        output_dir=tmp_path / "qwen-trace",
        step_id="prefill",
        model_name="Qwen3.5-0.8B-4bit",
    )
    assert validate_package(package, check_payloads=True) == []
    assert package.manifest.format_version == "1.0"
    names = [region.name for region in package.regions]
    assert "TransformerBlock@layers.3" in names
    assert "Attention@layers.3.self_attn" in names
    assert "QuantizedLinear@layers.3.self_attn.q_proj" in names

    quantized = [
        value for value in package.graph.values if value.quantization is not None
    ]
    assert len(quantized) == 1
    weight_value = quantized[0]
    assert weight_value.qualified_name == "layers.3.self_attn.q_proj.weight"
    assert weight_value.dtype == "uint4"
    assert weight_value.shape == (out_features, in_features)
    spec = weight_value.quantization
    assert spec.scheme == "mlx-affine-uint4/v1"
    assert spec.storage_dtype == "uint4"
    assert spec.logical_shape == (out_features, in_features)
    assert spec.granularity == "per_group"
    assert spec.axis == 1
    assert spec.group_size == 64
    assert spec.parameter_shape == (out_features, in_features // 64)

    scales_value = package.graph.value(spec.scale_value_id)
    biases_value = package.graph.value(spec.bias_value_id)
    assert scales_value.dtype == biases_value.dtype == "bfloat16"
    assert scales_value.shape == biases_value.shape == (out_features, in_features // 64)
    scales_view = codec.read(
        package.tensor_payload_path(scales_value.capture.payload)
    )
    biases_view = codec.read(
        package.tensor_payload_path(biases_value.capture.payload)
    )
    assert np.array_equal(scales_view.data, scales_bits)
    assert np.array_equal(biases_view.data, biases_bits)

    weight_view = codec.read(
        package.tensor_payload_path(weight_value.capture.payload)
    )
    dequantized = dequantize_mlx_affine(
        weight_view,
        spec,
        values={spec.scale_value_id: scales_view, spec.bias_value_id: biases_view},
    )
    dequantized_mlx = mx.dequantize(
        weight_mx,
        scales_mx,
        biases_mx,
        group_size=64,
        bits=4,
        mode="affine",
    )
    expected = _to_float32(dequantized_mlx)
    np.testing.assert_allclose(dequantized, expected, rtol=2e-2, atol=2e-3)


class _TinyLmLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.proj(x)


class _TinyLmLinearModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = [_TinyLmLayer()]
        self.received_inputs: mx.array | None = None
        self.received_cache: object = None

    def __call__(self, inputs: mx.array, cache: object = None) -> tuple[mx.array, object]:
        self.received_inputs = inputs
        self.received_cache = cache
        hidden = inputs.astype(mx.float32)
        for layer in self.layers:
            hidden = layer(hidden)
        return hidden, cache


def test_trace_mlx_lm_step_works_without_mlx_lm_on_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import builtins

    from inferref.frontend.mlx.mlx_lm import trace_mlx_lm_step

    real_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "mlx_lm" or name.startswith("mlx_lm."):
            raise ModuleNotFoundError("No module named 'resource'", name="resource")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "mlx_lm", raising=False)
    monkeypatch.setattr(builtins, "__import__", blocked_import)

    model = _TinyLmLinearModel()
    tokens = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    package = trace_mlx_lm_step(
        model,
        tokens,
        output_dir=tmp_path / "lm-trace",
        step_id="prefill",
        model_name="tiny-mlx-lm",
    )
    assert validate_package(package, check_payloads=True) == []
    names = [region.name for region in package.regions]
    assert "WholeModel@prefill" in names
    assert "TransformerBlock@layers.0" in names
    assert "Linear@layers.0.proj" in names
    assert model.received_inputs is not None
    assert model.received_inputs.shape == (1, 4)
    assert model.received_cache is None
    assert "mlx_lm" not in sys.modules

    with pytest.raises(HierarchicalTraceError, match=r"2D \[batch, seq_len\]"):
        trace_mlx_lm_step(
            model,
            mx.array([1, 2, 3, 4], dtype=mx.int32),
            output_dir=tmp_path / "lm-1d",
        )
