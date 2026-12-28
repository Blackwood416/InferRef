"""Real-MLX integration coverage for microscaling and MoE switch-linear leaves.

Marked ``@pytest.mark.mlx`` and skipped cleanly when ``mlx.core`` is absent.
Run with an environment that has ``mlx`` installed, e.g.
``python -m pytest tests/mlx/test_mlx_microscaling_integration.py -q``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core", reason="MLX integration tests need real mlx")
nn = pytest.importorskip("mlx.nn", reason="MLX integration tests need mlx.nn")

from inferref.frontend.mlx import convert
from inferref.frontend.mlx.hierarchical import compile_mlx_step_trace
from inferref.ir.validate import validate_package
from inferref.quantization.importers.mlx import (
    import_mlx_microscaling_weight,
    unpack_mlx_uint32_weight,
)
from inferref.quantization.reference import (
    dequantize_mlx_affine,
    dequantize_mlx_microscaling,
    mlx_mxfp4_linear_w4a16,
    mlx_mxfp8_linear_w8a16,
    mlx_nvfp4_linear_w4a16,
    switch_linear_mlx_reference,
)
from inferref.quantization.spec import (
    MLX_MICROSCALING_SCALE_DTYPES,
    MLX_MICROSCALING_SCHEMES,
)
from inferref.tensor import codec
from inferref.tensor.codec import contiguous_stride

pytestmark = pytest.mark.mlx

MICROSCALING_CASES = [
    ("mxfp4", 4, 32),
    ("mxfp8", 8, 32),
    ("nvfp4", 4, 16),
]

LINEAR_HELPERS = {
    "mxfp4": mlx_mxfp4_linear_w4a16,
    "mxfp8": mlx_mxfp8_linear_w8a16,
    "nvfp4": mlx_nvfp4_linear_w4a16,
}


def _tensor_view(data: np.ndarray, dtype: str) -> codec.TensorView:
    """Wrap numpy data in a TensorView, preserving rank-0 scalar shape."""
    raw = np.asarray(data)
    contiguous = np.ascontiguousarray(raw).reshape(raw.shape)
    return codec.TensorView(
        dtype=dtype,
        shape=contiguous.shape,
        stride=contiguous_stride(contiguous.shape),
        storage_offset=0,
        data=contiguous,
    )


def _quantized_linear_model(proj: nn.Module) -> nn.Module:
    class Model(nn.Module):
        def __init__(self, proj: nn.Module) -> None:
            super().__init__()
            self.proj = proj

        def __call__(self, x: mx.array) -> mx.array:
            return self.proj(x)

    return Model(proj)


class QuantizedSwitchLinear(nn.Module):
    """Minimal MoE switch-linear module for MLX 0.33.0 tests.

    MLX 0.33.0 has no ``nn.QuantizedSwitchLinear``; this module holds the 3D
    packed weight/scales (+ affine biases and optional nvfp4 ``global_scale``)
    and gathers the selected expert rows via ``mx.gather_qmm``. CPU
    ``mx.gather_qmm`` rejects ``global_scale``, so the nvfp4 global-scale path
    dequantizes with ``mx.dequantize`` and multiplies the gathered experts.
    """

    def __init__(
        self,
        weight: mx.array,
        scales: mx.array,
        *,
        bits: int,
        group_size: int,
        mode: str,
        biases: mx.array | None = None,
        global_scale: mx.array | None = None,
    ) -> None:
        super().__init__()
        self.weight = weight
        self.scales = scales
        self.bits = bits
        self.group_size = group_size
        self.mode = mode
        if biases is not None:
            self.biases = biases
        if global_scale is not None:
            self.global_scale = global_scale

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        if getattr(self, "global_scale", None) is not None:
            decoded = mx.dequantize(
                self.weight,
                self.scales,
                group_size=self.group_size,
                bits=self.bits,
                mode=self.mode,
                global_scale=self.global_scale,
                dtype=mx.float32,
            )
            selected = mx.take(decoded, indices, axis=0)
            product = mx.matmul(
                mx.expand_dims(x.astype(mx.float32), -2),
                mx.swapaxes(selected, -1, -2),
            )
            return mx.squeeze(product, axis=-2)
        result = mx.gather_qmm(
            mx.expand_dims(x, -2),
            self.weight,
            self.scales,
            getattr(self, "biases", None),
            rhs_indices=indices,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
        )
        return mx.squeeze(result, axis=-2)


class _SwitchLayer(nn.Module):
    def __init__(self, switch: nn.Module) -> None:
        super().__init__()
        self.switch = switch

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        return self.switch(x, indices)


class _SwitchModel(nn.Module):
    def __init__(self, switch: nn.Module) -> None:
        super().__init__()
        self.layers = [_SwitchLayer(switch)]

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        return self.layers[0](x, indices)


# -- importer parity -------------------------------------------------------


@pytest.mark.parametrize(
    "mode,bits,group_size,global_scale",
    [
        ("mxfp4", 4, 32, None),
        ("mxfp8", 8, 32, None),
        ("nvfp4", 4, 16, None),
        ("nvfp4", 4, 16, 3.0),
        ("nvfp4", 4, 16, -0.25),
        ("nvfp4", 4, 16, 0.0),
    ],
)
def test_mx_quantize_import_dequantize_microscaling_bit_exact(
    mode: str, bits: int, group_size: int, global_scale: float | None
) -> None:
    mx.random.seed(11)
    source = mx.random.normal((8, 128)).astype(mx.float32)
    global_scale_mx = (
        mx.array(np.asarray(global_scale, dtype=np.float32))
        if global_scale is not None
        else None
    )
    if global_scale_mx is None:
        quantized = mx.quantize(
            source, group_size=group_size, bits=bits, mode=mode
        )
    else:
        quantized = mx.quantize(
            source,
            group_size=group_size,
            bits=bits,
            mode=mode,
            global_scale=global_scale_mx,
        )
    assert len(quantized) == 2
    packed, scales = quantized
    if global_scale_mx is None:
        expected = mx.dequantize(
            packed,
            scales,
            group_size=group_size,
            bits=bits,
            mode=mode,
            dtype=mx.float32,
        )
    else:
        expected = mx.dequantize(
            packed,
            scales,
            group_size=group_size,
            bits=bits,
            mode=mode,
            global_scale=global_scale_mx,
            dtype=mx.float32,
        )
    assert expected.dtype == mx.float32

    packed_np, packed_dtype = convert.to_numpy(packed)
    scales_np, scales_dtype = convert.to_numpy(scales)
    assert packed_dtype == "uint32"
    assert scales_dtype == "uint8"
    global_scale_np = (
        np.asarray(global_scale, dtype=np.float32)
        if global_scale is not None
        else None
    )
    imported = import_mlx_microscaling_weight(
        packed_np,
        scales_np,
        mode=mode,
        scale_value_id=1,
        global_scale=global_scale_np,
        global_scale_value_id=2 if global_scale_np is not None else None,
    )
    spec = imported.spec
    scheme = f"mlx-{mode}/v1"
    assert spec.scheme == scheme
    assert spec.storage_dtype == MLX_MICROSCALING_SCHEMES[scheme]
    assert spec.logical_shape == (8, 128)
    assert spec.parameter_shape == (8, 128 // group_size)
    assert spec.axis == 1
    assert spec.group_size == group_size
    assert spec.global_scale_value_id == (
        2 if global_scale_np is not None else None
    )
    assert np.array_equal(
        imported.codes, unpack_mlx_uint32_weight(packed_np, bits=bits)
    )

    weight_view = _tensor_view(imported.codes, spec.storage_dtype)
    values = {
        1: _tensor_view(
            imported.parameters[1], MLX_MICROSCALING_SCALE_DTYPES[scheme]
        )
    }
    if global_scale_np is not None:
        values[2] = _tensor_view(imported.parameters[2], "float32")
    dequantized = dequantize_mlx_microscaling(
        weight_view, spec, values=values
    )
    assert np.array_equal(dequantized, np.array(expected, dtype=np.float32))


@pytest.mark.parametrize(
    "mode,bits,group_size", [("mxfp4", 4, 32), ("mxfp8", 8, 32)]
)
def test_mx_microscaling_e8m0_edge_scales_bit_exact(
    mode: str, bits: int, group_size: int
) -> None:
    mx.random.seed(12)
    source = mx.random.normal((4, 64)).astype(mx.float32)
    packed, scales = mx.quantize(
        source, group_size=group_size, bits=bits, mode=mode
    )
    packed_np, _ = convert.to_numpy(packed)
    scales_np, _ = convert.to_numpy(scales)
    assert scales_np.shape == (4, 64 // group_size)
    edge_bytes = np.asarray([0, 1, 126, 127], dtype=np.uint8)
    scales_np = np.resize(edge_bytes, scales_np.shape).copy()
    mx_scales = mx.array(scales_np)
    expected = mx.dequantize(
        packed,
        mx_scales,
        group_size=group_size,
        bits=bits,
        mode=mode,
        dtype=mx.float32,
    )
    imported = import_mlx_microscaling_weight(
        packed_np, scales_np, mode=mode, scale_value_id=1
    )
    spec = imported.spec
    weight_view = _tensor_view(imported.codes, spec.storage_dtype)
    scale_view = _tensor_view(
        imported.parameters[1], MLX_MICROSCALING_SCALE_DTYPES[spec.scheme]
    )
    dequantized = dequantize_mlx_microscaling(
        weight_view, spec, values={1: scale_view}
    )
    assert np.array_equal(dequantized, np.array(expected, dtype=np.float32))


@pytest.mark.parametrize("mode,bits,group_size", MICROSCALING_CASES)
def test_mx_quantized_linear_from_linear_import_parity(
    mode: str, bits: int, group_size: int
) -> None:
    mx.random.seed(70 + bits)
    linear = nn.Linear(64, 8, bias=False)
    linear.weight = mx.random.normal((8, 64)).astype(mx.float16)
    quantized = nn.QuantizedLinear.from_linear(
        linear, group_size=group_size, bits=bits, mode=mode
    )
    assert quantized.biases is None
    weight_np, weight_dtype = convert.to_numpy(quantized.weight)
    scales_np, scales_dtype = convert.to_numpy(quantized.scales)
    assert (weight_dtype, scales_dtype) == ("uint32", "uint8")
    imported = import_mlx_microscaling_weight(
        weight_np, scales_np, mode=mode, scale_value_id=1
    )
    spec = imported.spec
    weight_view = _tensor_view(imported.codes, spec.storage_dtype)
    scale_view = _tensor_view(
        imported.parameters[1], MLX_MICROSCALING_SCALE_DTYPES[spec.scheme]
    )
    dequantized = dequantize_mlx_microscaling(
        weight_view, spec, values={1: scale_view}
    )
    expected = np.array(
        mx.dequantize(
            quantized.weight,
            quantized.scales,
            group_size=group_size,
            bits=bits,
            mode=mode,
            dtype=mx.float32,
        ),
        dtype=np.float32,
    )
    assert np.array_equal(dequantized, expected)


# -- QuantizedLinear frontend parity --------------------------------------


@pytest.mark.parametrize("mode,bits,group_size", MICROSCALING_CASES)
@pytest.mark.parametrize("with_bias", [False, True])
def test_real_mlx_quantized_linear_microscaling_trace_and_parity(
    tmp_path: Path, mode: str, bits: int, group_size: int, with_bias: bool
) -> None:
    mx.random.seed(20 + bits)
    in_features, out_features = 64, 8
    layer = nn.QuantizedLinear(
        in_features,
        out_features,
        group_size=group_size,
        bits=bits,
        mode=mode,
        bias=with_bias,
    )
    source = mx.random.normal((out_features, in_features)).astype(mx.float32)
    packed, scales = mx.quantize(
        source, group_size=group_size, bits=bits, mode=mode
    )
    layer.weight = packed
    layer.scales = scales
    assert layer.biases is None
    if with_bias:
        assert layer.bias.dtype == mx.float32
        assert layer.bias.shape == (out_features,)
        layer.bias = mx.random.normal((out_features,)).astype(mx.float32)
    else:
        assert getattr(layer, "bias", None) is None
    assert getattr(layer, "global_scale", None) is None

    x = mx.random.normal((2, in_features)).astype(mx.float16)
    y = layer(x)
    model = _quantized_linear_model(layer)
    package = compile_mlx_step_trace(
        model,
        x,
        output_dir=tmp_path / f"trace-{mode}-{with_bias}",
        step_id="prefill",
        model_name=f"mlx-{mode}",
        seed=7,
    )
    assert validate_package(package, check_payloads=True) == []
    names = [region.name for region in package.regions]
    assert "WholeModel@prefill" in names
    assert "QuantizedLinear@proj" in names

    quantized = [
        value for value in package.graph.values if value.quantization is not None
    ]
    assert len(quantized) == 1
    weight = quantized[0]
    scheme = f"mlx-{mode}/v1"
    storage = MLX_MICROSCALING_SCHEMES[scheme]
    scale_dtype = MLX_MICROSCALING_SCALE_DTYPES[scheme]
    assert weight.qualified_name == "proj.weight"
    assert weight.dtype == storage
    assert weight.shape == (out_features, in_features)
    spec = weight.quantization
    assert spec.scheme == scheme
    assert spec.storage_dtype == storage
    assert spec.logical_shape == (out_features, in_features)
    assert spec.granularity == "per_group"
    assert spec.axis == 1
    assert spec.group_size == group_size
    assert spec.bias_value_id is None
    assert spec.global_scale_value_id is None

    scales_value = package.graph.value(spec.scale_value_id)
    assert scales_value.qualified_name == "proj.scales"
    assert scales_value.dtype == scale_dtype
    assert scales_value.shape == (out_features, in_features // group_size)
    weight_view = codec.read(
        package.tensor_payload_path(weight.capture.payload)
    )
    scales_view = codec.read(
        package.tensor_payload_path(scales_value.capture.payload)
    )
    packed_np, _ = convert.to_numpy(packed)
    scales_np, _ = convert.to_numpy(scales)
    assert np.array_equal(
        weight_view.data, unpack_mlx_uint32_weight(packed_np, bits=bits)
    )
    assert np.array_equal(scales_view.data, scales_np)

    values = {spec.scale_value_id: scales_view}
    dequantized = dequantize_mlx_microscaling(
        weight_view, spec, values=values
    )
    expected_dequant = np.array(
        mx.dequantize(
            packed,
            scales,
            group_size=group_size,
            bits=bits,
            mode=mode,
            dtype=mx.float32,
        ),
        dtype=np.float32,
    )
    assert np.array_equal(dequantized, expected_dequant)

    x_np, x_dtype = convert.to_numpy(x)
    assert x_dtype == "float16"
    reference = LINEAR_HELPERS[mode](
        x_np, weight_view, spec, values=values
    )
    assert reference.dtype == np.dtype("float16")
    op = next(
        op for op in package.graph.operators if op.op == "QuantizedLinear"
    )
    if with_bias:
        assert "bias" in op.keyword_args
        bias_value = package.graph.value(op.keyword_args["bias"].value_id)
        assert bias_value.qualified_name == "proj.bias"
        assert bias_value.dtype == "float32"
        assert bias_value.shape == (out_features,)
        bias_view = codec.read(
            package.tensor_payload_path(bias_value.capture.payload)
        )
        bias_np = np.array(layer.bias, dtype=np.float32)
        assert np.array_equal(bias_view.data, bias_np)
        matmul_only = mx.quantized_matmul(
            x,
            packed,
            scales=scales,
            biases=None,
            transpose=True,
            group_size=group_size,
            bits=bits,
            mode=mode,
        )
        np.testing.assert_array_equal(
            np.array(y, dtype=np.float32),
            np.array(matmul_only, dtype=np.float32) + bias_np,
        )
        np.testing.assert_allclose(
            reference.astype(np.float32),
            np.array(matmul_only, dtype=np.float32),
            rtol=1e-3,
            atol=2e-3,
        )
    else:
        assert "bias" not in op.keyword_args
        y_np, y_dtype = convert.to_numpy(y)
        assert y_dtype == "float16"
        np.testing.assert_allclose(
            reference.astype(np.float32),
            y_np.astype(np.float32),
            rtol=1e-3,
            atol=2e-3,
        )


def test_real_mlx_quantized_linear_nvfp4_global_scale_trace_and_reference(
    tmp_path: Path,
) -> None:
    mx.random.seed(31)
    in_features, out_features, group_size, bits = 64, 8, 16, 4
    global_scale_value = 3.0
    global_scale_mx = mx.array(
        np.asarray(global_scale_value, dtype=np.float32)
    )
    layer = nn.QuantizedLinear(
        in_features,
        out_features,
        group_size=group_size,
        bits=bits,
        mode="nvfp4",
        bias=False,
    )
    source = mx.random.normal((out_features, in_features)).astype(mx.float32)
    packed, scales = mx.quantize(
        source,
        group_size=group_size,
        bits=bits,
        mode="nvfp4",
        global_scale=global_scale_mx,
    )
    layer.weight = packed
    layer.scales = scales
    layer.global_scale = global_scale_mx
    assert layer.global_scale.dtype == mx.float32
    assert layer.global_scale.shape == ()

    x = mx.random.normal((2, in_features)).astype(mx.float16)
    model = _quantized_linear_model(layer)
    package = compile_mlx_step_trace(
        model,
        x,
        output_dir=tmp_path / "trace",
        step_id="prefill",
        model_name="mlx-nvfp4-gs",
        seed=7,
    )
    assert validate_package(package, check_payloads=True) == []
    quantized = [
        value for value in package.graph.values if value.quantization is not None
    ]
    assert len(quantized) == 1
    weight = quantized[0]
    spec = weight.quantization
    assert spec.global_scale_value_id is not None
    assert spec.global_scale_value_id not in (spec.scale_value_id, weight.id)
    assert spec.dependencies == (
        spec.scale_value_id,
        spec.global_scale_value_id,
    )
    global_value = package.graph.value(spec.global_scale_value_id)
    assert global_value.qualified_name == "proj.global_scale"
    assert global_value.dtype == "float32"
    assert global_value.shape == ()

    weight_view = codec.read(
        package.tensor_payload_path(weight.capture.payload)
    )
    scales_value = package.graph.value(spec.scale_value_id)
    scales_view = codec.read(
        package.tensor_payload_path(scales_value.capture.payload)
    )
    global_view = codec.read(
        package.tensor_payload_path(global_value.capture.payload)
    )
    assert np.array_equal(
        global_view.data, np.asarray(global_scale_value, dtype=np.float32)
    )
    values = {
        spec.scale_value_id: scales_view,
        spec.global_scale_value_id: global_view,
    }
    dequantized = dequantize_mlx_microscaling(
        weight_view, spec, values=values
    )
    expected_dequant = np.array(
        mx.dequantize(
            packed,
            scales,
            group_size=group_size,
            bits=bits,
            mode="nvfp4",
            global_scale=global_scale_mx,
            dtype=mx.float32,
        ),
        dtype=np.float32,
    )
    assert np.array_equal(dequantized, expected_dequant)

    x_np, x_dtype = convert.to_numpy(x)
    assert x_dtype == "float16"
    reference = mlx_nvfp4_linear_w4a16(
        x_np, weight_view, spec, values=values
    )
    assert reference.dtype == np.dtype("float16")
    # MLX 0.33.0 QuantizedLinear.__call__ does not pass global_scale to
    # quantized_matmul, so parity is checked against the direct MLX call when
    # the installed MLX build supports it; older CPU builds omit that keyword.
    try:
        direct = mx.quantized_matmul(
            x,
            packed,
            scales=scales,
            biases=None,
            transpose=True,
            group_size=group_size,
            bits=bits,
            mode="nvfp4",
            global_scale=global_scale_mx,
        )
    except TypeError:
        dequantized_weight = mx.dequantize(
            packed,
            scales,
            group_size=group_size,
            bits=bits,
            mode="nvfp4",
            global_scale=global_scale_mx,
            dtype=mx.float16,
        )
        direct = mx.matmul(x, dequantized_weight.T)
    np.testing.assert_allclose(
        reference.astype(np.float32),
        np.array(direct, dtype=np.float32),
        rtol=1e-3,
        atol=2e-3,
    )
    without_global = mx.quantized_matmul(
        x,
        packed,
        scales=scales,
        biases=None,
        transpose=True,
        group_size=group_size,
        bits=bits,
        mode="nvfp4",
    )
    np.testing.assert_array_equal(
        np.array(layer(x), dtype=np.float32),
        np.array(without_global, dtype=np.float32),
    )


# -- QuantizedSwitchLinear MoE parity -------------------------------------


@pytest.mark.parametrize(
    "mode,bits,group_size",
    [
        ("affine", 4, 32),
        ("affine", 3, 32),
        ("mxfp4", 4, 32),
        ("mxfp8", 8, 32),
        ("nvfp4", 4, 16),
    ],
)
def test_real_mlx_quantized_switch_linear_trace_and_parity(
    tmp_path: Path, mode: str, bits: int, group_size: int
) -> None:
    mx.random.seed(50 + bits)
    experts, out_features, in_features = 3, 4, 64
    source = mx.random.normal((experts, out_features, in_features)).astype(
        mx.float32
    )
    quantized = mx.quantize(
        source, group_size=group_size, bits=bits, mode=mode
    )
    if mode == "affine":
        assert len(quantized) == 3
        packed, scales, biases = quantized
    else:
        assert len(quantized) == 2
        packed, scales = quantized
        biases = None

    x = mx.random.normal((2, in_features)).astype(mx.float16)
    indices_np = np.asarray([0, 2], dtype=np.int32)
    indices = mx.array(indices_np)
    switch = QuantizedSwitchLinear(
        packed,
        scales,
        bits=bits,
        group_size=group_size,
        mode=mode,
        biases=biases,
    )
    y = switch(x, indices)
    model = _SwitchModel(switch)
    package = compile_mlx_step_trace(
        model,
        [x, indices],
        output_dir=tmp_path / f"trace-{mode}-{bits}",
        step_id="prefill",
        model_name=f"mlx-switch-{mode}",
        seed=7,
    )
    assert validate_package(package, check_payloads=True) == []
    names = [region.name for region in package.regions]
    assert "WholeModel@prefill" in names
    assert "TransformerBlock@layers.0" in names
    assert "QuantizedSwitchLinear@layers.0.switch" in names

    operators = list(package.graph.ops_in_execution_order())
    assert [op.op for op in operators] == ["QuantizedSwitchLinear"]
    op = operators[0]
    input_refs = [item.value.value_id for item in package.graph.inputs]
    assert len(input_refs) == 2
    assert len(op.positional_args) == 3
    assert op.positional_args[0].value_id == input_refs[0]
    assert op.positional_args[1].value_id == input_refs[1]
    weight_value = package.graph.value(op.positional_args[2].value_id)
    assert weight_value.qualified_name == "layers.0.switch.weight"
    assert weight_value.role == "parameter"
    assert weight_value.shape == (experts, out_features, in_features)
    spec = weight_value.quantization
    assert spec.logical_shape == (experts, out_features, in_features)
    assert spec.granularity == "per_group"
    assert spec.axis == 2
    assert spec.group_size == group_size

    weight_view = codec.read(
        package.tensor_payload_path(weight_value.capture.payload)
    )
    scales_value = package.graph.value(spec.scale_value_id)
    scales_view = codec.read(
        package.tensor_payload_path(scales_value.capture.payload)
    )
    if mode == "affine":
        scheme = f"mlx-affine-uint{bits}/v1"
        assert spec.scheme == scheme
        assert spec.storage_dtype == {4: "uint4", 3: "uint8"}[bits]
        assert weight_value.dtype == spec.storage_dtype
        assert scales_value.dtype == "float32"
        assert scales_value.shape == (
            experts,
            out_features,
            in_features // group_size,
        )
        biases_value = package.graph.value(spec.bias_value_id)
        assert biases_value.dtype == "float32"
        assert biases_value.shape == scales_value.shape
        biases_view = codec.read(
            package.tensor_payload_path(biases_value.capture.payload)
        )
        values = {
            spec.scale_value_id: scales_view,
            spec.bias_value_id: biases_view,
        }
        dequantized = dequantize_mlx_affine(
            weight_view, spec, values=values
        )
        expected_dequant = np.array(
            mx.dequantize(
                packed,
                scales,
                biases,
                group_size=group_size,
                bits=bits,
                mode=mode,
                dtype=mx.float32,
            ),
            dtype=np.float32,
        )
    else:
        scheme = f"mlx-{mode}/v1"
        assert spec.scheme == scheme
        assert spec.storage_dtype == MLX_MICROSCALING_SCHEMES[scheme]
        assert weight_value.dtype == spec.storage_dtype
        assert scales_value.dtype == MLX_MICROSCALING_SCALE_DTYPES[scheme]
        assert scales_value.shape == (
            experts,
            out_features,
            in_features // group_size,
        )
        assert spec.bias_value_id is None
        assert spec.global_scale_value_id is None
        values = {spec.scale_value_id: scales_view}
        dequantized = dequantize_mlx_microscaling(
            weight_view, spec, values=values
        )
        expected_dequant = np.array(
            mx.dequantize(
                packed,
                scales,
                group_size=group_size,
                bits=bits,
                mode=mode,
                dtype=mx.float32,
            ),
            dtype=np.float32,
        )
    assert np.array_equal(dequantized, expected_dequant)

    x_np, x_dtype = convert.to_numpy(x)
    assert x_dtype == "float16"
    reference = switch_linear_mlx_reference(
        x_np,
        indices_np,
        weight_view,
        spec,
        values=values,
        output_dtype="float16",
    )
    assert reference.dtype == np.dtype("float16")
    y_np = np.array(y)
    if mode == "affine":
        # Affine gather_qmm accumulates and returns float32 with float32 biases;
        # the reference rounds once to float16, so compare in float32.
        np.testing.assert_allclose(
            reference.astype(np.float32),
            y_np.astype(np.float32),
            rtol=1e-2,
            atol=2e-2,
        )
    else:
        np.testing.assert_allclose(
            reference.astype(np.float32),
            y_np.astype(np.float32),
            rtol=1e-3,
            atol=2e-3,
        )


def test_real_mlx_quantized_switch_linear_nvfp4_global_scale_trace(
    tmp_path: Path,
) -> None:
    mx.random.seed(61)
    experts, out_features, in_features = 3, 4, 64
    group_size, bits = 16, 4
    global_scale_value = -0.75
    global_scale_mx = mx.array(
        np.asarray(global_scale_value, dtype=np.float32)
    )
    source = mx.random.normal((experts, out_features, in_features)).astype(
        mx.float32
    )
    quantized = mx.quantize(
        source,
        group_size=group_size,
        bits=bits,
        mode="nvfp4",
        global_scale=global_scale_mx,
    )
    assert len(quantized) == 2
    packed, scales = quantized
    switch = QuantizedSwitchLinear(
        packed,
        scales,
        bits=bits,
        group_size=group_size,
        mode="nvfp4",
        global_scale=global_scale_mx,
    )
    x = mx.random.normal((2, in_features)).astype(mx.float16)
    indices_np = np.asarray([0, 2], dtype=np.int32)
    indices = mx.array(indices_np)
    y = switch(x, indices)
    model = _SwitchModel(switch)
    package = compile_mlx_step_trace(
        model,
        [x, indices],
        output_dir=tmp_path / "trace",
        step_id="prefill",
        model_name="mlx-switch-nvfp4-gs",
        seed=7,
    )
    assert validate_package(package, check_payloads=True) == []
    op = next(
        op
        for op in package.graph.operators
        if op.op == "QuantizedSwitchLinear"
    )
    weight_value = package.graph.value(op.positional_args[2].value_id)
    spec = weight_value.quantization
    assert spec.global_scale_value_id is not None
    assert spec.global_scale_value_id not in (
        spec.scale_value_id,
        weight_value.id,
    )
    assert spec.dependencies == (
        spec.scale_value_id,
        spec.global_scale_value_id,
    )
    weight_view = codec.read(
        package.tensor_payload_path(weight_value.capture.payload)
    )
    scales_value = package.graph.value(spec.scale_value_id)
    scales_view = codec.read(
        package.tensor_payload_path(scales_value.capture.payload)
    )
    global_value = package.graph.value(spec.global_scale_value_id)
    assert global_value.qualified_name == "layers.0.switch.global_scale"
    assert global_value.dtype == "float32"
    assert global_value.shape == ()
    global_view = codec.read(
        package.tensor_payload_path(global_value.capture.payload)
    )
    assert np.array_equal(
        global_view.data, np.asarray(global_scale_value, dtype=np.float32)
    )
    values = {
        spec.scale_value_id: scales_view,
        spec.global_scale_value_id: global_view,
    }
    dequantized = dequantize_mlx_microscaling(
        weight_view, spec, values=values
    )
    expected_dequant = np.array(
        mx.dequantize(
            packed,
            scales,
            group_size=group_size,
            bits=bits,
            mode="nvfp4",
            global_scale=global_scale_mx,
            dtype=mx.float32,
        ),
        dtype=np.float32,
    )
    assert np.array_equal(dequantized, expected_dequant)
    x_np, _ = convert.to_numpy(x)
    reference = switch_linear_mlx_reference(
        x_np,
        indices_np,
        weight_view,
        spec,
        values=values,
        output_dtype="float16",
    )
    np.testing.assert_allclose(
        reference.astype(np.float32),
        np.array(y, dtype=np.float32),
        rtol=1e-3,
        atol=2e-3,
    )
