"""Fake-MLX unit coverage for the optional MLX frontend (freeze §9).

Runs in core CI with numpy only: no torch and no real mlx are imported.
"""

from __future__ import annotations

import builtins
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from inferref.agent.service import alignment_init, alignment_narrow, alignment_plan
from inferref.frontend.mlx.convert import (
    MLXConversionError,
    materialize_array,
    to_numpy,
)
from inferref.frontend.mlx.hierarchical import (
    HierarchicalTraceError,
    compile_mlx_step_trace,
)
from inferref.ir.manifest import NamedVersion
from inferref.ir.validate import validate_package
from inferref.quantization.reference import (
    dequantize_mlx_affine,
    dequantize_mlx_microscaling,
)
from inferref.quantization.spec import (
    MLX_MICROSCALING_GROUP_SIZE,
    MLX_MICROSCALING_SCALE_DTYPES,
    MLX_MICROSCALING_SCHEMES,
)
from inferref.tensor import codec
from inferref.tensor.dtype_numpy import float32_to_bfloat16_bytes
from inferref.testcase.extract import extract_operator
from inferref.testcase.validate import validate_testcase

HIDDEN = 32
INTERMEDIATE = 64
GROUP_SIZE = 32
BITS = 4

MLX_STORAGE_DTYPES = {
    2: "uint2",
    3: "uint8",
    4: "uint4",
    5: "uint8",
    6: "uint8",
    8: "uint8",
}


def _pack_mlx_codes(codes: np.ndarray, bits: int) -> np.ndarray:
    """Reference MLX affine packing for fake quantized modules."""
    codes = np.asarray(codes, dtype=np.uint8)
    if bits in (2, 4, 8):
        pack_factor = 32 // bits
        grouped = codes.reshape(
            *codes.shape[:-1], codes.shape[-1] // pack_factor, pack_factor
        )
        words = np.zeros(grouped.shape[:-1], dtype=np.uint32)
        for slot in range(pack_factor):
            words |= grouped[..., slot].astype(np.uint32) << np.uint32(bits * slot)
        return np.ascontiguousarray(words)
    leading = codes.shape[:-1]
    rows = codes.reshape(-1, codes.shape[-1])
    encoded_rows = []
    for row in rows:
        raw = bytearray()
        if bits == 3:
            for start in range(0, row.size, 8):
                value = sum(int(row[start + i]) << (3 * i) for i in range(8))
                raw += bytes(
                    (value & 0xFF, (value >> 8) & 0xFF, (value >> 16) & 0xFF)
                )
        elif bits == 5:
            for start in range(0, row.size, 8):
                value = sum(int(row[start + i]) << (5 * i) for i in range(8))
                raw += bytes((value >> (8 * i)) & 0xFF for i in range(5))
        else:
            for start in range(0, row.size, 4):
                value = sum(int(row[start + i]) << (6 * i) for i in range(4))
                raw += bytes(
                    (value & 0xFF, (value >> 8) & 0xFF, (value >> 16) & 0xFF)
                )
        encoded_rows.append(np.frombuffer(bytes(raw), dtype="<u4"))
    return np.ascontiguousarray(
        np.array(encoded_rows, dtype=np.uint32).reshape(*leading, -1)
    )


def _unpack_mlx_codes(words: np.ndarray, bits: int) -> np.ndarray:
    """Reference MLX affine unpacking for fake quantized modules."""
    words = np.asarray(words, dtype=np.uint32)
    if bits in (2, 4, 8):
        pack_factor = 32 // bits
        shifts = np.arange(pack_factor, dtype=np.uint32) * np.uint32(bits)
        mask = np.uint32((1 << bits) - 1)
        codes = ((words[..., None] >> shifts) & mask).astype(np.uint8)
        return codes.reshape(*words.shape[:-1], words.shape[-1] * pack_factor)
    leading = words.shape[:-1]
    rows = words.reshape(-1, words.shape[-1])
    decoded_rows: list[list[int]] = []
    for row in rows:
        raw = row.astype("<u4").tobytes()
        values: list[int] = []
        if bits == 3:
            for offset in range(0, len(raw), 3):
                value = raw[offset] | (raw[offset + 1] << 8) | (raw[offset + 2] << 16)
                values.extend((value >> (3 * i)) & 0x7 for i in range(8))
        elif bits == 5:
            for offset in range(0, len(raw), 5):
                value = sum(raw[offset + j] << (8 * j) for j in range(5))
                values.extend((value >> (5 * i)) & 0x1F for i in range(8))
        else:
            for offset in range(0, len(raw), 3):
                value = raw[offset] | (raw[offset + 1] << 8) | (raw[offset + 2] << 16)
                values.extend((value >> (6 * i)) & 0x3F for i in range(4))
        decoded_rows.append(values)
    return np.array(decoded_rows, dtype=np.uint8).reshape(*leading, -1)


class FakeArray:
    """Minimal duck-typed MLX array with an explicit dtype name."""

    def __init__(self, data, dtype_name: str | None = None) -> None:
        self._data = np.asarray(data)
        self._dtype_name = dtype_name or str(self._data.dtype)

    @property
    def dtype(self) -> str:
        return self._dtype_name

    @property
    def shape(self) -> tuple[int, ...]:
        return self._data.shape

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self._data, dtype=dtype)

    def view(self, dtype):
        name = dtype if isinstance(dtype, str) else getattr(dtype, "name", str(dtype))
        return FakeArray(self._data.view(np.uint16), dtype_name=name)

    def __add__(self, other):
        return FakeArray(
            self._data + (other._data if isinstance(other, FakeArray) else other),
            dtype_name="float32",
        )

    def __mul__(self, other):
        return FakeArray(
            self._data * (other._data if isinstance(other, FakeArray) else other),
            dtype_name="float32",
        )

    def __rmul__(self, other):
        return self.__mul__(other)

    def __radd__(self, other):
        return self.__add__(other)


class FakeMx:
    """Fake mlx.core adapter; records eval calls."""

    __version__ = "0.0-fake"
    uint16 = "uint16"
    float32 = "float32"
    int32 = "int32"

    def __init__(self, device: str = "cpu:0") -> None:
        self.device = device
        self.eval_calls: list[tuple[object, ...]] = []
        self.eval_ids: set[int] = set()

    def eval(self, *arrays) -> None:
        self.eval_calls.append(arrays)
        for array in arrays:
            self.eval_ids.add(id(array))

    def default_device(self):
        return self.device

    def array(self, data, dtype=None):
        values = np.asarray(data, dtype=dtype)
        return FakeArray(values, str(values.dtype))


class FakeModule:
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


class FakeNorm(FakeModule):
    def __init__(self, size: int) -> None:
        super().__init__()
        self.weight = FakeArray(np.ones(size, dtype=np.float32))

    def __call__(self, x):
        self.last_input = x
        self.last_output = FakeArray(np.array(x) * np.array(self.weight), "float32")
        return self.last_output


class Linear(FakeModule):
    def __init__(self, out_features: int, in_features: int) -> None:
        super().__init__()
        rng = np.random.default_rng(out_features * 1000 + in_features)
        self.weight = FakeArray(rng.normal(size=(out_features, in_features)).astype(np.float32))
        self.bias = FakeArray(rng.normal(size=(out_features,)).astype(np.float32))

    def __call__(self, x):
        self.last_input = x
        value = np.array(x) @ np.array(self.weight).T + np.array(self.bias)
        self.last_output = FakeArray(value.astype(np.float32), "float32")
        return self.last_output


class QuantizedLinear(FakeModule):
    """Fake mlx.nn.QuantizedLinear supporting affine and microscaling modes."""

    def __init__(
        self,
        out_features: int,
        in_features: int,
        *,
        bits: int = BITS,
        group_size: int = GROUP_SIZE,
        mode: str = "affine",
        bias: bool = False,
        scales_dtype: str = "float32",
        global_scale: float | None = None,
    ) -> None:
        super().__init__()
        self.bits = bits
        self.group_size = group_size
        self.mode = mode
        self.out_features = out_features
        self.in_features = in_features
        rng = np.random.default_rng(7)
        if mode != "affine":
            if mode == "mxfp8":
                logical = rng.integers(0, 256, size=(out_features, in_features)).astype(
                    np.uint8
                )
                logical = np.where(
                    (logical & 0x7F) == 0x7F, np.uint8(0x38), logical
                ).astype(np.uint8)
            else:
                logical = rng.integers(
                    0, 16, size=(out_features, in_features)
                ).astype(np.uint8)
            self.codes = logical
            self.weight = FakeArray(_pack_mlx_codes(logical, bits), "uint32")
            parameter_shape = (out_features, in_features // group_size)
            if mode == "nvfp4":
                valid = np.asarray(
                    [0x38, 0x40, 0x3C, 0xB8, 0x30, 0x34], dtype=np.uint8
                )
                self.scale_bytes = np.resize(valid, parameter_shape)
            else:
                self.scale_bytes = rng.integers(
                    120, 134, size=parameter_shape, dtype=np.uint8
                )
            self.scales = FakeArray(self.scale_bytes, "uint8")
            self.biases = None
            if global_scale is not None:
                self.global_scale = FakeArray(
                    np.asarray(global_scale, dtype=np.float32), "float32"
                )
        else:
            logical = rng.integers(
                0, 1 << bits, size=(out_features, in_features)
            ).astype(np.uint8)
            self.codes = logical
            self.weight = FakeArray(_pack_mlx_codes(logical, bits))
            scale_values = rng.normal(
                size=(out_features, in_features // group_size)
            ).astype(np.float32)
            bias_values = rng.normal(
                size=(out_features, in_features // group_size)
            ).astype(np.float32)
            self.scale_values = scale_values
            self.bias_values = bias_values
            if scales_dtype == "bfloat16":
                self.scale_bits = float32_to_bfloat16_bytes(scale_values)
                self.bias_bits = float32_to_bfloat16_bytes(bias_values)
                self.scales = FakeArray(self.scale_bits, "bfloat16")
                self.biases = FakeArray(self.bias_bits, "bfloat16")
            else:
                self.scale_bits = None
                self.bias_bits = None
                self.scales = FakeArray(scale_values, scales_dtype)
                self.biases = FakeArray(bias_values, scales_dtype)
        if bias:
            self.bias = FakeArray(rng.normal(size=(out_features,)).astype(np.float32))

    def __call__(self, x):
        self.last_input = x
        xnp = np.array(x, dtype=np.float32)
        if self.mode != "affine":
            value = np.zeros(
                (*xnp.shape[:-1], self.out_features), dtype=np.float32
            )
            if hasattr(self, "bias"):
                value = value + np.array(self.bias, dtype=np.float32)
            if getattr(x, "dtype", "float32") == "float16":
                self.last_output = FakeArray(value.astype(np.float16), "float16")
            else:
                self.last_output = FakeArray(value, "float32")
            return self.last_output
        codes = _unpack_mlx_codes(np.array(self.weight), self.bits).astype(np.float32)
        scales = np.repeat(self.scale_values, self.group_size, axis=1)
        biases = np.repeat(self.bias_values, self.group_size, axis=1)
        value = xnp @ (codes * scales + biases).T
        if hasattr(self, "bias"):
            value = value + np.array(self.bias)
        self.last_output = FakeArray(value.astype(np.float32), "float32")
        return self.last_output


class QuantizedSwitchLinear(FakeModule):
    """Fake mlx.nn.QuantizedSwitchLinear with 3D affine/microscaling weight."""

    def __init__(
        self,
        experts: int = 3,
        out_features: int = 4,
        in_features: int = 64,
        *,
        bits: int = BITS,
        group_size: int = GROUP_SIZE,
        mode: str = "affine",
        bias: bool = False,
        global_scale: float | None = None,
    ) -> None:
        super().__init__()
        self.bits = bits
        self.group_size = group_size
        self.mode = mode
        self.experts = experts
        self.out_features = out_features
        self.in_features = in_features
        rng = np.random.default_rng(17)
        shape = (experts, out_features, in_features)
        parameter_shape = (experts, out_features, in_features // group_size)
        if mode == "affine":
            logical = rng.integers(0, 1 << bits, size=shape).astype(np.uint8)
            self.codes = logical
            self.weight = FakeArray(_pack_mlx_codes(logical, bits), "uint32")
            self.scale_values = rng.normal(size=parameter_shape).astype(np.float32)
            self.bias_values = rng.normal(size=parameter_shape).astype(np.float32)
            self.scales = FakeArray(self.scale_values, "float32")
            self.biases = FakeArray(self.bias_values, "float32")
        else:
            if mode == "mxfp8":
                logical = rng.integers(0, 256, size=shape).astype(np.uint8)
                logical = np.where(
                    (logical & 0x7F) == 0x7F, np.uint8(0x38), logical
                ).astype(np.uint8)
            else:
                logical = rng.integers(0, 16, size=shape).astype(np.uint8)
            self.codes = logical
            self.weight = FakeArray(_pack_mlx_codes(logical, bits), "uint32")
            if mode == "nvfp4":
                valid = np.asarray(
                    [0x38, 0x40, 0x3C, 0xB8, 0x30, 0x34], dtype=np.uint8
                )
                self.scale_bytes = np.resize(valid, parameter_shape)
            else:
                self.scale_bytes = rng.integers(
                    120, 134, size=parameter_shape, dtype=np.uint8
                )
            self.scales = FakeArray(self.scale_bytes, "uint8")
            self.biases = None
            if global_scale is not None:
                self.global_scale = FakeArray(
                    np.asarray(global_scale, dtype=np.float32), "float32"
                )
        if bias:
            self.bias = FakeArray(
                rng.normal(size=(experts, out_features)).astype(np.float32),
                "float32",
            )
        self.forward_calls = 0

    def __call__(self, x, indices):
        self.forward_calls += 1
        shape = (*np.asarray(x).shape[:-1], self.out_features)
        return FakeArray(np.zeros(shape, dtype=np.float32), "float32")


class FakeAttention(FakeModule):
    def __init__(self, quantized: bool = True, bias: bool = True) -> None:
        super().__init__()
        if quantized:
            self.q_proj = self.register(
                "q_proj",
                QuantizedLinear(
                    HIDDEN, HIDDEN, bias=bias, scales_dtype="bfloat16"
                ),
            )
        else:
            self.q_proj = self.register("q_proj", Linear(HIDDEN, HIDDEN))
        self.k_proj = self.register("k_proj", Linear(HIDDEN, HIDDEN))
        self.o_proj = self.register("o_proj", Linear(HIDDEN, HIDDEN))

    def __call__(self, x):
        query = self.q_proj(x)
        key = self.k_proj(x)
        out = self.o_proj(query)
        return FakeArray(np.array(out) + np.array(key), "float32")


class FakeMLP(FakeModule):
    def __init__(self) -> None:
        super().__init__()
        self.gate_proj = self.register("gate_proj", Linear(INTERMEDIATE, HIDDEN))
        self.down_proj = self.register("down_proj", Linear(HIDDEN, INTERMEDIATE))

    def __call__(self, x):
        return self.down_proj(self.gate_proj(x))


class FakeBlock(FakeModule):
    def __init__(self, quantized: bool = True, bias: bool = True) -> None:
        super().__init__()
        self.input_layernorm = self.register("input_layernorm", FakeNorm(HIDDEN))
        self.self_attn = self.register(
            "self_attn", FakeAttention(quantized, bias=bias)
        )
        self.mlp = self.register("mlp", FakeMLP())

    def __call__(self, x):
        hidden = self.input_layernorm(x)
        hidden = FakeArray(np.array(x) + np.array(self.self_attn(hidden)), "float32")
        return FakeArray(np.array(hidden) + np.array(self.mlp(hidden)), "float32")


class FakeLayers(FakeModule):
    def __init__(self, num_layers: int, quantized: bool = True) -> None:
        super().__init__()
        self._list = [
            FakeBlock(quantized=quantized, bias=(index == 0))
            for index in range(num_layers)
        ]

    def named_modules(self):
        out = [("", self)]
        for index, block in enumerate(self._list):
            for path, module in block.named_modules():
                out.append((f"{index}.{path}" if path else str(index), module))
        return out

    def __call__(self, x):
        for block in self._list:
            x = block(x)
        return x


class FakeModel(FakeModule):
    def __init__(self, num_layers: int = 2, quantized: bool = True) -> None:
        super().__init__()
        self.layers = FakeLayers(num_layers, quantized)
        self.lm_head = Linear(HIDDEN, HIDDEN)
        self.last_output = None

    def named_modules(self):
        out = [("", self)]
        for path, module in self.layers.named_modules():
            out.append((f"layers.{path}" if path else "layers", module))
        out.append(("lm_head", self.lm_head))
        return out

    def __call__(self, x):
        hidden = self.layers(x)
        self.last_output = self.lm_head(hidden)
        return self.last_output


def build_fake_model(
    *, num_layers: int = 2, quantized: bool = True
) -> tuple[FakeModel, FakeArray, FakeMx]:
    model = FakeModel(num_layers=num_layers, quantized=quantized)
    x = FakeArray(
        np.random.default_rng(3).normal(size=(2, HIDDEN)).astype(np.float32)
    )
    return model, x, FakeMx()


def compile_fake(tmp_path: Path, **kwargs):
    model, x, mx = build_fake_model(
        num_layers=kwargs.pop("num_layers", 2),
        quantized=kwargs.pop("quantized", True),
    )
    package = compile_mlx_step_trace(
        model,
        x,
        output_dir=tmp_path / "trace",
        step_id="prefill",
        model_name="fake-model",
        seed=123,
        mx=mx,
        **kwargs,
    )
    return model, x, mx, package


# -- convert -----------------------------------------------------------------


def test_convert_maps_supported_dtypes_and_returns_owned_contiguous() -> None:
    mx = FakeMx()
    cases = [
        ("float32", np.float32),
        ("float16", np.float16),
        ("uint8", np.uint8),
        ("uint32", np.uint32),
        ("int32", np.int32),
        ("int64", np.int64),
        ("bool", np.bool_),
    ]
    for name, numpy_dtype in cases:
        if name == "bool":
            values = np.array([[True, False], [False, True]])
        else:
            values = np.arange(6, dtype=numpy_dtype).reshape(2, 3)
        array = FakeArray(values, name)
        data, dtype = to_numpy(array, mx=mx)
        assert dtype == name
        assert data.dtype == np.dtype(numpy_dtype)
        assert data.flags.c_contiguous and data.flags.owndata
        assert np.array_equal(data, values)

    # A non-contiguous source is copied into canonical C order.
    transposed = np.arange(6, dtype=np.float32).reshape(3, 2).T
    assert not transposed.flags.c_contiguous
    data, dtype = to_numpy(FakeArray(transposed, "float32"), mx=mx)
    assert dtype == "float32"
    assert data.flags.c_contiguous and data.flags.owndata
    assert np.array_equal(data, transposed)
    assert data.base is None


def test_convert_bfloat16_preserves_raw_uint16_bits() -> None:
    bits = float32_to_bfloat16_bytes(np.array([1.0, -2.5, 0.125], dtype=np.float32))
    array = FakeArray(bits, "bfloat16")
    data, dtype = to_numpy(array, mx=FakeMx())
    assert dtype == "bfloat16"
    assert data.dtype == np.dtype("uint16")
    assert np.array_equal(data, bits)
    assert materialize_array(array, mx=FakeMx())[1] == "bfloat16"


def test_convert_rejects_unsupported_dtype() -> None:
    for name in ("float64", "int8", "uint16", "complex64"):
        array = FakeArray(np.zeros((2,), dtype=np.float64), name)
        with pytest.raises(MLXConversionError, match="unsupported MLX dtype"):
            to_numpy(array, mx=FakeMx())


def test_convert_evals_before_numpy_conversion() -> None:
    mx = FakeMx()

    class StrictArray(FakeArray):
        def __array__(self, dtype=None, copy=None):
            if id(self) not in mx.eval_ids:
                raise AssertionError("array was read before mx.eval")
            return super().__array__(dtype=dtype, copy=copy)

    array = StrictArray(np.array([1.0, 2.0], dtype=np.float32), "float32")
    data, dtype = to_numpy(array, mx=mx)
    assert dtype == "float32"
    assert np.array_equal(data, [1.0, 2.0])
    assert id(array) in mx.eval_ids


# -- hierarchical trace ------------------------------------------------------


def test_compile_mlx_step_trace_emits_nested_regions_and_payloads(tmp_path) -> None:
    model, x, mx, package = compile_fake(tmp_path)

    assert validate_package(package, check_payloads=True) == []
    assert package.manifest.format_version == "1.0"
    assert package.manifest.frontend == NamedVersion("mlx", "0.1")
    assert package.manifest.reference_framework == NamedVersion("mlx", "0.0-fake")
    assert package.manifest.model.name == "fake-model"
    assert package.manifest.execution.device == "cpu:0"
    assert package.manifest.capture.tensor_policy == "full"
    assert package.manifest.capture.source_mapping is False
    assert package.manifest.capture.module_mapping is True
    assert package.manifest.environment.packages["mlx"] == "0.0-fake"
    assert package.manifest.determinism.seed == 123

    region_names = [region.name for region in package.regions]
    expected_prefix = [
        "WholeModel@prefill",
        "TransformerBlock@layers.0",
        "FakeNorm@layers.0.input_layernorm",
        "Attention@layers.0.self_attn",
        "QuantizedLinear@layers.0.self_attn.q_proj",
        "Linear@layers.0.self_attn.k_proj",
        "Linear@layers.0.self_attn.o_proj",
        "MLP@layers.0.mlp",
        "Linear@layers.0.mlp.gate_proj",
        "Linear@layers.0.mlp.down_proj",
        "TransformerBlock@layers.1",
    ]
    assert region_names[: len(expected_prefix)] == expected_prefix
    assert "LMHead@lm_head" in region_names
    assert [region.id for region in package.regions] == list(
        range(len(package.regions))
    )
    for region in package.regions:
        assert region.creation_method == "module"
        assert region.source_ids == ()
        assert region.semantic is not None
        assert region.semantic.type == "semantic"
        assert region.semantic.confidence == 1.0

    # Every region is extractable and boundary-consistent.
    whole = package.regions[0]
    assert whole.node_ids == tuple(
        op.id for op in package.graph.ops_in_execution_order()
    )
    assert len(package.graph.operators) == 13  # 2 layers * 6 leaves + lm_head
    for index, op in enumerate(package.graph.ops_in_execution_order()):
        assert op.id == op.execution_index == index
        assert op.namespace == "mlx"
        assert op.overload == "module"
        assert op.canonical_name == f"mlx.{op.op}.module"

    # Full-capture payloads exist for every value and inputs/outputs are marked.
    assert package.root is not None
    for value in package.graph.values:
        assert value.capture.mode == "full"
        assert value.capture.payload is not None
        payload = package.tensor_payload_path(value.capture.payload)
        assert payload.is_file()
        assert payload.name == f"v{value.id:08d}.irtensor"
    roles = {value.role for value in package.graph.values}
    assert {"input", "output", "activation", "parameter"} <= roles
    assert len(package.graph.inputs) == 1
    assert package.graph.inputs[0].name == "input_0"
    assert package.graph.inputs[0].value.value_id == package.graph.value(0).id
    assert package.graph.value(package.graph.inputs[0].value.value_id).role == "input"
    output_value = package.graph.value(package.graph.outputs[0].value.value_id)
    assert output_value.role == "output"

    input_view = codec.read(package.tensor_payload_path(package.graph.value(0).capture.payload))
    assert np.array_equal(input_view.data, np.array(x))
    output_view = codec.read(
        package.tensor_payload_path(output_value.capture.payload)
    )
    assert np.array_equal(output_view.data, np.array(model.last_output))

    # Module records and module_stack follow the model hierarchy.
    op = next(op for op in package.graph.operators if op.op == "QuantizedLinear")
    assert package.module_path(op.module_stack) == "layers.0.self_attn.q_proj"
    assert len(op.module_stack) == 5  # root, layers, layers.0, self_attn, q_proj
    assert package.module(op.module_stack[0]).path == ""

    # mx.eval is called at captured boundaries (external input and outputs).
    assert id(x) in mx.eval_ids
    assert id(model.last_output) in mx.eval_ids
    leaf_outputs = [
        module.last_output
        for module in (
            model.layers._list[0].input_layernorm,
            model.layers._list[0].self_attn.q_proj,
            model.lm_head,
        )
    ]
    for output in leaf_outputs:
        assert id(output) in mx.eval_ids


def test_quantized_linear_leaf_quantization_and_bfloat16_preservation(tmp_path) -> None:
    model, _x, _mx, package = compile_fake(tmp_path)
    q_proj = model.layers._list[0].self_attn.q_proj
    assert isinstance(q_proj, QuantizedLinear)

    quantized_values = [
        value for value in package.graph.values if value.quantization is not None
    ]
    assert len(quantized_values) == 2  # one per layer

    by_qname = {value.qualified_name: value for value in quantized_values}
    weight = by_qname["layers.0.self_attn.q_proj.weight"]
    assert weight.dtype == "uint4"
    assert weight.shape == (HIDDEN, HIDDEN)
    assert weight.role == "parameter"
    spec = weight.quantization
    assert spec is not None
    assert spec.scheme == "mlx-affine-uint4/v1"
    assert spec.storage_dtype == "uint4"
    assert spec.logical_shape == (HIDDEN, HIDDEN)
    assert spec.granularity == "per_group"
    assert spec.axis == 1
    assert spec.group_size == GROUP_SIZE

    scales = package.graph.value(spec.scale_value_id)
    biases = package.graph.value(spec.bias_value_id)
    assert scales.qualified_name == "layers.0.self_attn.q_proj.scales"
    assert biases.qualified_name == "layers.0.self_attn.q_proj.biases"
    assert scales.role == biases.role == "parameter"
    assert scales.shape == biases.shape == (HIDDEN, HIDDEN // GROUP_SIZE)
    assert scales.dtype == "bfloat16"
    assert biases.dtype == "bfloat16"

    scale_view = codec.read(
        package.tensor_payload_path(scales.capture.payload)
    )
    bias_view = codec.read(package.tensor_payload_path(biases.capture.payload))
    assert scale_view.dtype == "bfloat16"
    assert scale_view.data.dtype == np.dtype("uint16")
    assert np.array_equal(scale_view.data, q_proj.scale_bits)
    assert np.array_equal(bias_view.data, q_proj.bias_bits)

    op = next(
        op
        for op in package.graph.operators
        if op.op == "QuantizedLinear"
        and package.module_path(op.module_stack) == "layers.0.self_attn.q_proj"
    )
    assert len(op.positional_args) == 2
    assert op.positional_args[1].value_id == weight.id
    assert "bias" in op.keyword_args
    bias_value = package.graph.value(op.keyword_args["bias"].value_id)
    assert bias_value.qualified_name == "layers.0.self_attn.q_proj.bias"
    assert bias_value.role == "parameter"

    # Second layer has no unquantized bias keyword argument.
    op1 = next(
        op
        for op in package.graph.operators
        if op.op == "QuantizedLinear"
        and package.module_path(op.module_stack) == "layers.1.self_attn.q_proj"
    )
    assert len(op1.positional_args) == 2
    assert "bias" not in op1.keyword_args


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("scales_dtype", ["float32", "bfloat16"])
def test_quantized_linear_leaf_supports_all_affine_bit_widths(
    tmp_path, bits, scales_dtype
) -> None:
    class Root(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.proj = self.register(
                "proj",
                QuantizedLinear(
                    4,
                    64,
                    bits=bits,
                    group_size=GROUP_SIZE,
                    scales_dtype=scales_dtype,
                ),
            )

        def __call__(self, x):
            return self.proj(x)

    model = Root()
    x = FakeArray(
        np.random.default_rng(3).normal(size=(2, 64)).astype(np.float32)
    )
    package = compile_mlx_step_trace(
        model,
        x,
        output_dir=tmp_path / f"trace-{bits}-{scales_dtype}",
        mx=FakeMx(),
    )
    assert validate_package(package, check_payloads=True) == []
    quantized = [
        value for value in package.graph.values if value.quantization is not None
    ]
    assert len(quantized) == 1
    weight = quantized[0]
    spec = weight.quantization
    expected_storage = MLX_STORAGE_DTYPES[bits]
    assert spec.scheme == f"mlx-affine-uint{bits}/v1"
    assert spec.storage_dtype == expected_storage
    assert weight.dtype == expected_storage
    assert weight.shape == (4, 64)
    assert spec.logical_shape == (4, 64)
    assert spec.parameter_shape == (4, 2)
    assert spec.group_size == GROUP_SIZE
    scales_value = package.graph.value(spec.scale_value_id)
    biases_value = package.graph.value(spec.bias_value_id)
    assert scales_value.dtype == scales_dtype
    assert biases_value.dtype == scales_dtype
    weight_view = codec.read(package.tensor_payload_path(weight.capture.payload))
    scales_view = codec.read(package.tensor_payload_path(scales_value.capture.payload))
    biases_view = codec.read(package.tensor_payload_path(biases_value.capture.payload))
    dequantized = dequantize_mlx_affine(
        weight_view,
        spec,
        values={spec.scale_value_id: scales_view, spec.bias_value_id: biases_view},
    )
    proj = model.proj
    indices = np.arange(64) // GROUP_SIZE
    if scales_dtype == "float32":
        expected_dequant = (
            proj.codes.astype(np.float32) * proj.scale_values[:, indices]
            + proj.bias_values[:, indices]
        )
        np.testing.assert_array_equal(dequantized, expected_dequant)
        expected_linear = np.array(x) @ expected_dequant.T
        np.testing.assert_allclose(
            np.array(proj.last_output), expected_linear, rtol=0, atol=1e-6
        )
    else:
        assert np.array_equal(scales_view.data, proj.scale_bits)
        assert np.array_equal(biases_view.data, proj.bias_bits)
        expected_dequant = (
            proj.codes.astype(np.float32) * scales_view.as_float32()[:, indices]
            + biases_view.as_float32()[:, indices]
        )
        np.testing.assert_array_equal(dequantized, expected_dequant)


def test_include_leaf_quantization_false_keeps_plain_trace(tmp_path) -> None:
    _model, _x, _mx, package = compile_fake(
        tmp_path, include_leaf_quantization=False
    )
    assert package.manifest.format_version == "0.1"
    assert all(value.quantization is None for value in package.graph.values)
    assert validate_package(package, check_payloads=True) == []
    op = next(op for op in package.graph.operators if op.op == "QuantizedLinear")
    assert len(op.positional_args) == 1


def test_execution_device_normalisation(tmp_path) -> None:
    model, x, mx = build_fake_model(num_layers=1, quantized=False)
    mx.device = "metal:1"
    package = compile_mlx_step_trace(
        model, x, output_dir=tmp_path / "trace", mx=mx
    )
    assert package.manifest.execution.device == "metal:1"
    assert package.manifest.format_version == "0.1"


def test_flat_model_with_linear_child_is_allowed(tmp_path) -> None:
    class Flat(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.proj = self.register("proj", Linear(4, 8))

        def __call__(self, x):
            return self.proj(x)

    model = Flat()
    x = FakeArray(np.ones((2, 8), dtype=np.float32))
    package = compile_mlx_step_trace(
        model, x, output_dir=tmp_path / "trace", mx=FakeMx()
    )
    assert [region.name for region in package.regions] == [
        "WholeModel@step",
        "Linear@proj",
    ]
    assert validate_package(package, check_payloads=True) == []


def test_alignment_service_init_plan_narrow_on_compiled_trace(tmp_path) -> None:
    _model, _x, _mx, package = compile_fake(tmp_path, num_layers=2)
    assert package.root is not None
    engine = tmp_path / "engine.py"
    engine.write_text(
        "import sys, shutil\n"
        "from pathlib import Path\n"
        "tc, out = Path(sys.argv[1]), Path(sys.argv[2])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "shutil.copytree(tc / 'reference', out, dirs_exist_ok=True)\n",
        encoding="utf-8",
    )
    adapter = tmp_path / "adapter.json"
    adapter.write_text(
        json.dumps(
            {
                "format": "inferref-engine-adapter",
                "format_version": "0.2",
                "name": "mlx-copy-engine",
                "target_device": "cpu",
                "capabilities": {
                    "device_types": ["cpu"],
                    "dtypes": ["float32"],
                    "max_rank": 4,
                },
                "command": [
                    "{python}",
                    str(engine),
                    "{testcase}",
                    "{output}",
                ],
            }
        ),
        encoding="utf-8",
    )
    session_dir = tmp_path / "session"
    init = alignment_init(
        package.root, adapter, session_dir=session_dir, name="mlx-fake"
    )
    assert init.status == "pass"
    plan = alignment_plan(session_dir)
    assert plan.status == "ok"
    assert plan.data["recommended_boundary"]
    narrow = alignment_narrow(session_dir)
    assert narrow.status == "ok"
    assert "narrowing" in narrow.data
    assert "classification" in narrow.data


def test_class_call_is_restored_when_model_raises(tmp_path) -> None:
    class Broken(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.proj = self.register("proj", Linear(4, 8))

        def __call__(self, x):
            self.proj(x)
            raise RuntimeError("boom")

    model = Broken()
    x = FakeArray(np.ones((2, 8), dtype=np.float32))
    original_model_call = type(model).__dict__["__call__"]
    original_linear_call = Linear.__dict__["__call__"]
    with pytest.raises(RuntimeError, match="boom"):
        compile_mlx_step_trace(
            model, x, output_dir=tmp_path / "trace", mx=FakeMx()
        )
    assert type(model).__dict__["__call__"] is original_model_call
    assert Linear.__dict__["__call__"] is original_linear_call


def test_class_call_is_restored_when_quantized_validation_fails(tmp_path) -> None:
    model, x, mx = build_fake_model(num_layers=1, quantized=True)
    model.layers._list[0].self_attn.q_proj.bits = 7
    original_model_call = type(model).__dict__["__call__"]
    original_quant_call = QuantizedLinear.__dict__["__call__"]
    with pytest.raises(HierarchicalTraceError, match="unsupported bits"):
        compile_mlx_step_trace(
            model, x, output_dir=tmp_path / "trace", mx=mx
        )
    assert type(model).__dict__["__call__"] is original_model_call
    assert QuantizedLinear.__dict__["__call__"] is original_quant_call


# -- error cases -------------------------------------------------------------


def test_layer_pattern_mismatch_raises(tmp_path) -> None:
    model, x, mx = build_fake_model(num_layers=1, quantized=False)
    with pytest.raises(HierarchicalTraceError, match="no decoder layer modules"):
        compile_mlx_step_trace(
            model,
            x,
            output_dir=tmp_path / "trace",
            layer_pattern=r"(?:^|\.)blocks\.\d+$",
            mx=mx,
        )


def test_model_without_selected_modules_raises(tmp_path) -> None:
    class Unknown(FakeModule):
        def __call__(self, x):
            return x

    class Root(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.helper = self.register("helper", Unknown())

        def __call__(self, x):
            return self.helper(x)

    with pytest.raises(HierarchicalTraceError, match="no selected modules"):
        compile_mlx_step_trace(
            Root(),
            FakeArray(np.ones((2, 4), dtype=np.float32)),
            output_dir=tmp_path / "trace",
            mx=FakeMx(),
        )


def _single_quantized_model() -> tuple[FakeModule, FakeArray]:
    class Root(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.proj = self.register("proj", QuantizedLinear(4, GROUP_SIZE))

        def __call__(self, x):
            return self.proj(x)

    model = Root()
    x = FakeArray(np.ones((2, GROUP_SIZE), dtype=np.float32))
    return model, x


@pytest.mark.parametrize(
    ("attribute", "value", "match"),
    [
        ("bits", 1, "unsupported bits"),
        ("bits", 7, "unsupported bits"),
        ("group_size", 16, "unsupported group_size"),
        ("mode", "q4", "unsupported mode"),
        ("biases", None, "missing or non-tensor biases"),
        ("weight", None, "missing or non-tensor weight"),
    ],
)
def test_invalid_quantized_leaf_fails_closed(tmp_path, attribute, value, match) -> None:
    model, x = _single_quantized_model()
    setattr(model.proj, attribute, value)
    with pytest.raises(HierarchicalTraceError, match=match):
        compile_mlx_step_trace(
            model, x, output_dir=tmp_path / "trace", mx=FakeMx()
        )


def test_non_tensor_step_output_raises(tmp_path) -> None:
    class Container(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.proj = self.register("proj", Linear(4, 8))

        def __call__(self, x):
            return (self.proj(x),)

    with pytest.raises(HierarchicalTraceError, match="must be a tensor"):
        compile_mlx_step_trace(
            Container(),
            FakeArray(np.ones((2, 8), dtype=np.float32)),
            output_dir=tmp_path / "trace",
            mx=FakeMx(),
        )


def test_non_tensor_leaf_output_raises(tmp_path) -> None:
    class BadNorm(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.weight = FakeArray(np.ones(4, dtype=np.float32))

        def __call__(self, x):
            return 1.0

    class Root(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.norm = self.register("norm", BadNorm())

        def __call__(self, x):
            return self.norm(x)

    with pytest.raises(HierarchicalTraceError, match="leaf module .* single tensor"):
        compile_mlx_step_trace(
            Root(),
            FakeArray(np.ones((2, 4), dtype=np.float32)),
            output_dir=tmp_path / "trace",
            mx=FakeMx(),
        )


# -- lazy package exports and mlx_lm helper ---------------------------------


def test_lazy_exports_raise_guidance_when_mlx_missing(monkeypatch) -> None:
    import inferref.frontend.mlx as mlx_pkg

    real_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "mlx" or name.startswith("mlx."):
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    with pytest.raises(ImportError, match=r"inferref\[mlx\]"):
        _ = mlx_pkg.compile_mlx_step_trace
    with pytest.raises(ImportError, match=r"inferref\[mlx\]"):
        _ = mlx_pkg.trace_mlx_lm_step
    assert callable(mlx_pkg.to_numpy)


def test_trace_mlx_lm_step_fake_prefill_and_decode_without_mlx_lm(
    tmp_path, monkeypatch
) -> None:
    from inferref.frontend.mlx import mlx_lm

    real_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "mlx_lm" or name.startswith("mlx_lm."):
            raise ModuleNotFoundError("No module named 'resource'", name="resource")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "mlx_lm", raising=False)
    monkeypatch.setattr(builtins, "__import__", blocked_import)

    class TinyLm(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.layers = FakeLayers(1, quantized=False)

        def named_modules(self):
            out = [("", self)]
            for path, module in self.layers.named_modules():
                out.append((f"layers.{path}" if path else "layers", module))
            return out

        def __call__(self, inputs, cache=None):
            self.received_cache = cache
            self.received_inputs = inputs
            hidden = self.layers(FakeArray(np.ones((1, HIDDEN), dtype=np.float32)))
            return (hidden, cache)

    model = TinyLm()
    mx = FakeMx()
    tokens = FakeArray(np.zeros((1, 4), dtype=np.int32), "int32")
    package = mlx_lm.trace_mlx_lm_step(
        model,
        tokens,
        output_dir=tmp_path / "prefill",
        step_id="prefill",
        model_name="tiny-lm",
        mx=mx,
    )
    assert package.manifest.model.name == "tiny-lm"
    assert validate_package(package, check_payloads=True) == []
    assert "WholeModel@prefill" in [region.name for region in package.regions]
    assert model.received_cache is None
    assert model.received_inputs is tokens

    cache = object()
    decode_tokens = FakeArray(np.zeros((1, 1), dtype=np.int32), "int32")
    decode = mlx_lm.trace_mlx_lm_step(
        model,
        decode_tokens,
        cache=cache,
        output_dir=tmp_path / "decode",
        step_id="decode",
        model_name="tiny-lm",
        mx=FakeMx(),
    )
    assert model.received_cache is cache
    assert validate_package(decode, check_payloads=True) == []
    assert "WholeModel@decode" in [region.name for region in decode.regions]


@pytest.mark.parametrize(
    "tokens",
    [[1, 2, 3], (1, 2, 3), []],
    ids=["list-1d", "tuple-1d", "empty-list"],
)
def test_trace_mlx_lm_step_rejects_1d_or_empty_python_tokens(
    tmp_path, tokens
) -> None:
    from inferref.frontend.mlx import mlx_lm

    with pytest.raises(HierarchicalTraceError) as excinfo:
        mlx_lm.trace_mlx_lm_step(
            object(),
            tokens,
            output_dir=tmp_path / "trace",
            mx=FakeMx(),
        )
    message = str(excinfo.value)
    assert "2D" in message
    assert "[batch, seq_len]" in message


def test_trace_mlx_lm_step_rejects_ragged_2d_python_tokens(tmp_path) -> None:
    from inferref.frontend.mlx import mlx_lm

    with pytest.raises(
        HierarchicalTraceError, match="rectangular 2D \\[batch, seq_len\\]"
    ):
        mlx_lm.trace_mlx_lm_step(
            object(),
            [[1, 2], [3, 4, 5]],
            output_dir=tmp_path / "trace",
            mx=FakeMx(),
        )


def test_trace_mlx_lm_step_rejects_1d_array_tokens(tmp_path) -> None:
    from inferref.frontend.mlx import mlx_lm

    tokens = FakeArray(np.array([1, 2, 3], dtype=np.int32), "int32")
    with pytest.raises(HierarchicalTraceError, match=r"2D \[batch, seq_len\]"):
        mlx_lm.trace_mlx_lm_step(
            object(),
            tokens,
            output_dir=tmp_path / "trace",
            mx=FakeMx(),
        )


@pytest.mark.parametrize(
    "tokens",
    [[[1, 2, 3, 4]], ((1, 2, 3, 4),)],
    ids=["nested-list", "nested-tuple"],
)
def test_trace_mlx_lm_step_accepts_2d_nested_token_sequences(
    tmp_path, tokens
) -> None:
    from inferref.frontend.mlx import mlx_lm

    class TinyLm(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.layers = FakeLayers(1, quantized=False)

        def named_modules(self):
            out = [("", self)]
            for path, module in self.layers.named_modules():
                out.append((f"layers.{path}" if path else "layers", module))
            return out

        def __call__(self, inputs, cache=None):
            self.received_inputs = inputs
            hidden = self.layers(FakeArray(np.ones((1, HIDDEN), dtype=np.float32)))
            return hidden

    model = TinyLm()
    package = mlx_lm.trace_mlx_lm_step(
        model,
        tokens,
        output_dir=tmp_path / "trace",
        step_id="prefill",
        mx=FakeMx(),
    )
    assert validate_package(package, check_payloads=True) == []
    assert isinstance(model.received_inputs, FakeArray)
    assert model.received_inputs.dtype == "int32"
    assert model.received_inputs.shape == (1, 4)
    np.testing.assert_array_equal(
        np.asarray(model.received_inputs), np.array([[1, 2, 3, 4]], dtype=np.int32)
    )


def test_layers_without_recognized_leaf_ops_raises(tmp_path) -> None:
    class Opaque(FakeModule):
        def __call__(self, x):
            return x

    class Block(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = self.register("self_attn", Opaque())

        def __call__(self, x):
            return self.self_attn(x)

    class Layers(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.block = Block()

        def named_modules(self):
            out = [("", self), ("0", self.block)]
            out.extend(
                (f"0.{path}" if path else "0", module)
                for path, module in self.block.named_modules()
                if path
            )
            return out

        def __call__(self, x):
            return self.block(x)

    class Model(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.layers = Layers()

        def named_modules(self):
            return [("", self)] + [
                (f"layers.{path}" if path else "layers", module)
                for path, module in self.layers.named_modules()
            ]

        def __call__(self, x):
            return self.layers(x)

    x = FakeArray(np.zeros((2, HIDDEN), dtype=np.float32))
    with pytest.raises(HierarchicalTraceError, match="no leaf module operators"):
        compile_mlx_step_trace(
            Model(), x, output_dir=tmp_path / "trace", mx=FakeMx()
        )


def test_quantized_embedding_maps_to_embedding_and_attaches_quantization(
    tmp_path,
) -> None:
    class QuantizedEmbedding(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.bits = 4
            self.group_size = 32
            self.mode = "affine"
            rng = np.random.default_rng(5)
            logical = rng.integers(0, 16, size=(8, 64)).astype(np.uint32)
            reshaped = logical.reshape(8, 8, 8)
            shifts = np.arange(8, dtype=np.uint32) * np.uint32(4)
            packed = np.sum(reshaped << shifts, axis=-1, dtype=np.uint32).astype(
                np.uint32
            )
            self.weight = FakeArray(packed)
            self.scales = FakeArray(
                rng.normal(size=(8, 2)).astype(np.float32)
            )
            self.biases = FakeArray(
                rng.normal(size=(8, 2)).astype(np.float32)
            )

        def __call__(self, indices):
            rows = int(np.asarray(indices).shape[0])
            return FakeArray(np.zeros((rows, 64), dtype=np.float32))

    class Model(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = self.register(
                "embed_tokens", QuantizedEmbedding()
            )

        def __call__(self, indices):
            return self.embed_tokens(indices)

    indices = FakeArray(np.array([0, 1], dtype=np.int32), "int32")
    package = compile_mlx_step_trace(
        Model(),
        indices,
        output_dir=tmp_path / "trace",
        step_id="prefill",
        mx=FakeMx(),
    )
    assert "Embedding@embed_tokens" in [region.name for region in package.regions]
    quantized = [
        value for value in package.graph.values if value.quantization is not None
    ]
    assert len(quantized) == 1
    assert quantized[0].quantization.scheme == "mlx-affine-uint4/v1"
    assert validate_package(package, check_payloads=True) == []


def _quantized_embedding(
    vocab: int = 8, dims: int = 64, *, bits: int = 4, group_size: int = 32
) -> FakeModule:
    class QuantizedEmbedding(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.bits = bits
            self.group_size = group_size
            self.mode = "affine"
            rng = np.random.default_rng(5)
            logical = rng.integers(
                0, 1 << bits, size=(vocab, dims)
            ).astype(np.uint8)
            self.weight = FakeArray(_pack_mlx_codes(logical, bits))
            self.scales = FakeArray(
                rng.normal(size=(vocab, dims // group_size)).astype(np.float32)
            )
            self.biases = FakeArray(
                rng.normal(size=(vocab, dims // group_size)).astype(np.float32)
            )
            self.lookup_calls = 0
            self.as_linear_calls = 0

        def __call__(self, indices):
            self.lookup_calls += 1
            rows = int(np.asarray(indices).shape[0])
            return FakeArray(np.zeros((rows, dims), dtype=np.float32))

        def as_linear(self, hidden):
            self.as_linear_calls += 1
            shape = (*np.asarray(hidden).shape[:-1], vocab)
            return FakeArray(np.zeros(shape, dtype=np.float32))

    return QuantizedEmbedding()


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
def test_tied_quantized_embedding_as_linear_is_captured_and_shares_quantization(
    tmp_path, bits
) -> None:
    embed = _quantized_embedding(bits=bits)
    original_as_linear = type(embed).__dict__["as_linear"]
    original_call = type(embed).__dict__["__call__"]

    class TiedModel(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = self.register("embed_tokens", embed)

        def __call__(self, indices):
            hidden = self.embed_tokens(indices)
            return self.embed_tokens.as_linear(hidden)

    model = TiedModel()
    indices = FakeArray(np.array([0, 1], dtype=np.int32), "int32")
    package = compile_mlx_step_trace(
        model,
        indices,
        output_dir=tmp_path / "trace",
        step_id="prefill",
        mx=FakeMx(),
    )
    assert validate_package(package, check_payloads=True) == []
    assert embed.lookup_calls == 1
    assert embed.as_linear_calls == 1

    names = [region.name for region in package.regions]
    assert "Embedding@embed_tokens" in names
    assert "QuantizedLinear@embed_tokens.as_linear" in names

    operators = list(package.graph.ops_in_execution_order())
    assert [op.op for op in operators] == ["Embedding", "QuantizedLinear"]
    embedding_op, as_linear_op = operators
    assert package.module_path(as_linear_op.module_stack) == "embed_tokens"
    assert embedding_op.result.value_id == as_linear_op.positional_args[0].value_id
    weight_id = embedding_op.positional_args[1].value_id
    assert as_linear_op.positional_args[1].value_id == weight_id

    quantized = [
        value for value in package.graph.values if value.quantization is not None
    ]
    assert len(quantized) == 1
    weight = quantized[0]
    assert weight.id == weight_id
    assert weight.qualified_name == "embed_tokens.weight"
    assert weight.dtype == MLX_STORAGE_DTYPES[bits]
    assert weight.shape == (8, 64)
    spec = weight.quantization
    assert spec.scheme == f"mlx-affine-uint{bits}/v1"
    assert spec.storage_dtype == MLX_STORAGE_DTYPES[bits]
    assert spec.logical_shape == (8, 64)
    assert spec.parameter_shape == (8, 2)
    assert spec.group_size == 32
    assert package.graph.value(spec.scale_value_id).qualified_name == (
        "embed_tokens.scales"
    )
    assert package.graph.value(spec.bias_value_id).qualified_name == (
        "embed_tokens.biases"
    )

    # Class-level patches are restored after compile and the method still works.
    assert type(embed).__dict__["as_linear"] is original_as_linear
    assert type(embed).__dict__["__call__"] is original_call
    embed.as_linear(FakeArray(np.zeros((2, 64), dtype=np.float32)))
    assert embed.as_linear_calls == 2


def test_plain_embedding_as_linear_is_captured_as_lmhead(tmp_path) -> None:
    class Embedding(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.weight = FakeArray(np.zeros((8, 64), dtype=np.float32))

        def __call__(self, indices):
            rows = int(np.asarray(indices).shape[0])
            return FakeArray(np.zeros((rows, 64), dtype=np.float32))

        def as_linear(self, hidden):
            shape = (*np.asarray(hidden).shape[:-1], 8)
            return FakeArray(np.zeros(shape, dtype=np.float32))

    embed = Embedding()
    original_as_linear = type(embed).__dict__["as_linear"]

    class TiedModel(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = self.register("embed_tokens", embed)

        def __call__(self, indices):
            hidden = self.embed_tokens(indices)
            return self.embed_tokens.as_linear(hidden)

    package = compile_mlx_step_trace(
        TiedModel(),
        FakeArray(np.array([0, 1], dtype=np.int32), "int32"),
        output_dir=tmp_path / "trace",
        step_id="prefill",
        mx=FakeMx(),
    )
    assert validate_package(package, check_payloads=True) == []
    names = [region.name for region in package.regions]
    assert "Embedding@embed_tokens" in names
    assert "LMHead@embed_tokens.as_linear" in names
    operators = list(package.graph.ops_in_execution_order())
    assert [op.op for op in operators] == ["Embedding", "LMHead"]
    assert all(value.quantization is None for value in package.graph.values)
    assert type(embed).__dict__["as_linear"] is original_as_linear


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
def test_multi_input_quantized_leaf_fails_closed(tmp_path, bits) -> None:
    class UnknownMoEQuant(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.bits = bits
            self.group_size = 32
            self.mode = "affine"
            rng = np.random.default_rng(11)
            self.weight = FakeArray(
                rng.integers(0, 2**31, size=(4, bits), dtype=np.uint32)
            )
            self.scales = FakeArray(
                rng.normal(size=(4, 1)).astype(np.float32)
            )
            self.biases = FakeArray(
                rng.normal(size=(4, 1)).astype(np.float32)
            )
            self.forward_calls = 0

        def __call__(self, x, indices):
            self.forward_calls += 1
            return FakeArray(np.asarray(x, dtype=np.float32))

    switch = UnknownMoEQuant()
    original_call = type(switch).__dict__["__call__"]

    class Model(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.switch = self.register("switch", switch)

        def __call__(self, x, indices):
            return self.switch(x, indices)

    x = FakeArray(np.ones((2, 32), dtype=np.float32))
    indices = FakeArray(np.array([0, 1], dtype=np.int32), "int32")
    with pytest.raises(HierarchicalTraceError, match="multi-input") as excinfo:
        compile_mlx_step_trace(
            Model(),
            [x, indices],
            output_dir=tmp_path / "trace",
            mx=FakeMx(),
        )
    message = str(excinfo.value)
    assert "2 tensor inputs" in message
    assert "QuantizedSwitchLinear" in message
    assert switch.forward_calls == 1
    assert type(switch).__dict__["__call__"] is original_call


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
def test_3d_expert_stack_quantized_leaf_fails_closed(tmp_path, bits) -> None:
    class QuantizedLinear(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.bits = bits
            self.group_size = 32
            self.mode = "affine"
            rng = np.random.default_rng(12)
            self.weight = FakeArray(
                rng.integers(0, 2**31, size=(2, 4, bits), dtype=np.uint32)
            )
            self.scales = FakeArray(
                rng.normal(size=(2, 4, 1)).astype(np.float32)
            )
            self.biases = FakeArray(
                rng.normal(size=(2, 4, 1)).astype(np.float32)
            )
            self.forward_calls = 0

        def __call__(self, x, indices):
            self.forward_calls += 1
            return FakeArray(np.asarray(x, dtype=np.float32))

    switch = QuantizedLinear()

    class Model(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.switch = self.register("switch", switch)

        def __call__(self, x, indices):
            return self.switch(x, indices)

    x = FakeArray(np.ones((2, 32), dtype=np.float32))
    indices = FakeArray(np.array([0, 1], dtype=np.int32), "int32")
    with pytest.raises(HierarchicalTraceError, match=r"rank 2 \(2D\)") as excinfo:
        compile_mlx_step_trace(
            Model(),
            [x, indices],
            output_dir=tmp_path / "trace",
            mx=FakeMx(),
        )
    assert "multi-expert/MoE" in str(excinfo.value)
    assert switch.forward_calls == 0


def test_granularity_region_and_module_produce_distinct_regions(tmp_path) -> None:
    _, _, _, region_package = compile_fake(tmp_path / "region")
    _, _, _, module_package = compile_fake(
        tmp_path / "module", granularity="module"
    )
    region_names = [region.name for region in region_package.regions]
    module_names = [region.name for region in module_package.regions]
    assert "WholeModel@prefill" in region_names
    assert "WholeModel@prefill" in module_names
    for name in (
        "TransformerBlock@layers.0",
        "Attention@layers.0.self_attn",
        "MLP@layers.0.mlp",
    ):
        assert name in region_names
        assert name not in module_names
    assert not any(
        name.startswith(("TransformerBlock@", "Attention@", "MLP@"))
        for name in module_names
    )
    assert "QuantizedLinear@layers.0.self_attn.q_proj" in region_names
    assert "QuantizedLinear@layers.0.self_attn.q_proj" in module_names
    assert "FakeNorm@layers.0.input_layernorm" in module_names
    assert len(module_package.graph.operators) == len(
        region_package.graph.operators
    )
    assert validate_package(module_package, check_payloads=True) == []


def test_subclass_super_call_is_captured_once(tmp_path) -> None:
    class SubLinear(Linear):
        def __call__(self, x):
            return super().__call__(x)

    class Attention(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = self.register(
                "q_proj", SubLinear(HIDDEN, HIDDEN)
            )
            self.k_proj = self.register("k_proj", Linear(HIDDEN, HIDDEN))

        def __call__(self, x):
            q = self.q_proj(x)
            k = self.k_proj(x)
            return FakeArray(np.array(q) + np.array(k), "float32")

    class Block(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = self.register("self_attn", Attention())

        def __call__(self, x):
            return self.self_attn(x)

    class Layers(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.block = Block()

        def named_modules(self):
            out = [("", self), ("0", self.block)]
            out.extend(
                (f"0.{path}", module)
                for path, module in self.block.named_modules()
                if path
            )
            return out

        def __call__(self, x):
            return self.block(x)

    class Model(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.layers = Layers()

        def named_modules(self):
            return [("", self)] + [
                (f"layers.{path}" if path else "layers", module)
                for path, module in self.layers.named_modules()
            ]

        def __call__(self, x):
            return self.layers(x)

    x = FakeArray(
        np.random.default_rng(3).normal(size=(2, HIDDEN)).astype(np.float32)
    )
    package = compile_mlx_step_trace(
        Model(),
        x,
        output_dir=tmp_path / "trace",
        step_id="prefill",
        mx=FakeMx(),
    )
    assert len(package.graph.operators) == 2
    names = [region.name for region in package.regions]
    assert names.count("Linear@layers.0.self_attn.q_proj") == 1
    assert names.count("Linear@layers.0.self_attn.k_proj") == 1
    assert validate_package(package, check_payloads=True) == []


def test_bfloat16_view_is_evaluated_before_numpy() -> None:
    mx = FakeMx()
    bits = float32_to_bfloat16_bytes(
        np.array([[1.0, -2.0]], dtype=np.float32)
    )

    class LazyView(FakeArray):
        def __array__(self, dtype=None, copy=None):
            assert id(self) in mx.eval_ids, (
                "bfloat16 uint16 view was read before mx.eval"
            )
            return np.asarray(self._data, dtype=dtype)

    class Bf16Array(FakeArray):
        def view(self, dtype):
            name = (
                dtype
                if isinstance(dtype, str)
                else getattr(dtype, "name", str(dtype))
            )
            self.viewed = LazyView(self._data.view(np.uint16), name)
            return self.viewed

    array = Bf16Array(bits, "bfloat16")
    data, name = to_numpy(array, mx=mx)
    assert name == "bfloat16"
    assert id(array.viewed) in mx.eval_ids
    assert np.array_equal(data, bits)


# -- microscaling leaf capture ----------------------------------------------

MICROSCALING_CASES = [
    ("mxfp4", 4, 32),
    ("mxfp8", 8, 32),
    ("nvfp4", 4, 16),
]


def _single_microscaling_model(
    mode: str,
    bits: int,
    group_size: int,
    *,
    bias: bool = False,
    global_scale: float | None = None,
):
    class Root(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.proj = self.register(
                "proj",
                QuantizedLinear(
                    4,
                    64,
                    bits=bits,
                    group_size=group_size,
                    mode=mode,
                    bias=bias,
                    global_scale=global_scale,
                ),
            )

        def __call__(self, x):
            return self.proj(x)

    model = Root()
    x = FakeArray(
        np.random.default_rng(3).normal(size=(2, 64)).astype(np.float32),
        "float32",
    )
    return model, x


def _switch_model(switch: QuantizedSwitchLinear) -> FakeModule:
    class Block(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.switch = self.register("switch", switch)

        def __call__(self, x, indices):
            return self.switch(x, indices)

    class Model(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.block = Block()

        def named_modules(self):
            return [
                ("", self),
                ("layers.0", self.block),
                ("layers.0.switch", self.block.switch),
            ]

        def __call__(self, x, indices):
            return self.block(x, indices)

    return Model()


@pytest.mark.parametrize("mode,bits,group_size", MICROSCALING_CASES)
@pytest.mark.parametrize("with_bias", [False, True])
def test_quantized_linear_microscaling_trace_and_payloads(
    tmp_path, mode, bits, group_size, with_bias
) -> None:
    model, x = _single_microscaling_model(
        mode, bits, group_size, bias=with_bias
    )
    package = compile_mlx_step_trace(
        model,
        x,
        output_dir=tmp_path / f"trace-{mode}-{with_bias}",
        step_id="prefill",
        model_name="fake-micro",
        seed=7,
        mx=FakeMx(),
    )
    assert validate_package(package, check_payloads=True) == []
    scheme = f"mlx-{mode}/v1"
    storage = MLX_MICROSCALING_SCHEMES[scheme]
    scale_dtype = MLX_MICROSCALING_SCALE_DTYPES[scheme]
    assert group_size == MLX_MICROSCALING_GROUP_SIZE[scheme]

    quantized = [
        value for value in package.graph.values if value.quantization is not None
    ]
    assert len(quantized) == 1
    weight = quantized[0]
    assert weight.qualified_name == "proj.weight"
    assert weight.role == "parameter"
    assert weight.dtype == storage
    assert weight.shape == (4, 64)
    spec = weight.quantization
    assert spec.scheme == scheme
    assert spec.storage_dtype == storage
    assert spec.logical_shape == (4, 64)
    assert spec.granularity == "per_group"
    assert spec.axis == 1
    assert spec.group_size == group_size
    assert spec.bias_value_id is None
    assert spec.global_scale_value_id is None
    assert spec.parameter_shape == (4, 64 // group_size)
    assert spec.dependencies == (spec.scale_value_id,)

    scales_value = package.graph.value(spec.scale_value_id)
    assert scales_value.qualified_name == "proj.scales"
    assert scales_value.role == "parameter"
    assert scales_value.dtype == scale_dtype
    assert scales_value.shape == (4, 64 // group_size)
    proj = model.proj
    scales_view = codec.read(
        package.tensor_payload_path(scales_value.capture.payload)
    )
    assert scales_view.dtype == scale_dtype
    assert scales_view.data.dtype == np.dtype("uint8")
    assert np.array_equal(scales_view.data, proj.scale_bytes)
    weight_view = codec.read(
        package.tensor_payload_path(weight.capture.payload)
    )
    assert weight_view.dtype == storage
    assert weight_view.shape == (4, 64)
    assert np.array_equal(weight_view.data, proj.codes)
    dequantized = dequantize_mlx_microscaling(
        weight_view, spec, values={spec.scale_value_id: scales_view}
    )
    assert dequantized.shape == (4, 64)
    assert dequantized.dtype == np.dtype("float32")

    op = next(
        op for op in package.graph.operators if op.op == "QuantizedLinear"
    )
    assert len(op.positional_args) == 2
    assert op.positional_args[1].value_id == weight.id
    if with_bias:
        assert "bias" in op.keyword_args
        bias_value = package.graph.value(op.keyword_args["bias"].value_id)
        assert bias_value.qualified_name == "proj.bias"
        assert bias_value.role == "parameter"
        assert bias_value.dtype == "float32"
        assert bias_value.shape == (4,)
    else:
        assert "bias" not in op.keyword_args
    names = [region.name for region in package.regions]
    assert "WholeModel@prefill" in names
    assert "QuantizedLinear@proj" in names


@pytest.mark.parametrize("global_scale", [2.5, -0.5, 0.0])
def test_quantized_linear_nvfp4_global_scale_trace(
    tmp_path, global_scale
) -> None:
    model, x = _single_microscaling_model(
        "nvfp4", 4, 16, global_scale=global_scale
    )
    package = compile_mlx_step_trace(
        model,
        x,
        output_dir=tmp_path / f"trace-gs-{global_scale}",
        mx=FakeMx(),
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
    assert spec.dependencies == (spec.scale_value_id, spec.global_scale_value_id)
    global_value = package.graph.value(spec.global_scale_value_id)
    assert global_value.qualified_name == "proj.global_scale"
    assert global_value.role == "parameter"
    assert global_value.dtype == "float32"
    assert global_value.shape == ()
    global_view = codec.read(
        package.tensor_payload_path(global_value.capture.payload)
    )
    assert global_view.dtype == "float32"
    assert global_view.shape == ()
    assert global_view.data.dtype == np.dtype("float32")
    assert np.array_equal(
        global_view.data, np.asarray(global_scale, dtype=np.float32)
    )
    scales_value = package.graph.value(spec.scale_value_id)
    scales_view = codec.read(
        package.tensor_payload_path(scales_value.capture.payload)
    )
    weight_view = codec.read(
        package.tensor_payload_path(weight.capture.payload)
    )
    dequantized = dequantize_mlx_microscaling(
        weight_view,
        spec,
        values={
            spec.scale_value_id: scales_view,
            spec.global_scale_value_id: global_view,
        },
    )
    assert dequantized.shape == (4, 64)


def test_quantized_linear_nvfp4_explicit_none_global_scale_omits_dependency(
    tmp_path,
) -> None:
    model, x = _single_microscaling_model("nvfp4", 4, 16)
    model.proj.global_scale = None
    package = compile_mlx_step_trace(
        model, x, output_dir=tmp_path / "trace", mx=FakeMx()
    )
    assert validate_package(package, check_payloads=True) == []
    weight = next(
        value for value in package.graph.values if value.quantization is not None
    )
    assert weight.quantization.global_scale_value_id is None


@pytest.mark.parametrize(
    "mode,bits,group_size,contract",
    [
        ("mxfp4", 4, 32, "linear/mlx-mxfp4-w4a16/v1"),
        ("mxfp8", 8, 32, "linear/mlx-mxfp8-w8a16/v1"),
        ("nvfp4", 4, 16, "linear/mlx-nvfp4-w4a16/v1"),
    ],
)
def test_quantized_linear_microscaling_extracts_valid_testcase(
    tmp_path, mode, bits, group_size, contract
) -> None:
    global_scale = 2.0 if mode == "nvfp4" else None
    model, _x = _single_microscaling_model(
        mode, bits, group_size, global_scale=global_scale
    )
    x = FakeArray(
        np.random.default_rng(3).normal(size=(2, 64)).astype(np.float16),
        "float16",
    )
    package = compile_mlx_step_trace(
        model, x, output_dir=tmp_path / f"trace-{mode}", mx=FakeMx()
    )
    assert validate_package(package, check_payloads=True) == []
    result = extract_operator(
        package,
        0,
        tmp_path / f"case-{mode}",
        name=f"frontend-{mode}",
        input_names=("x", "weight"),
        output_names=("y",),
        contracts=(contract,),
        origin={"trace": "fake-mlx", "operator_id": 0},
    )
    assert validate_testcase(result.path).valid


SWITCH_CASES = [
    ("affine", 4, 32),
    ("affine", 3, 32),
    ("mxfp4", 4, 32),
    ("mxfp8", 8, 32),
    ("nvfp4", 4, 16),
]


@pytest.mark.parametrize("mode,bits,group_size", SWITCH_CASES)
@pytest.mark.parametrize("with_bias", [False, True])
def test_quantized_switch_linear_trace_affine_and_microscaling(
    tmp_path, mode, bits, group_size, with_bias
) -> None:
    experts, out_features, in_features = 3, 4, 64
    switch = QuantizedSwitchLinear(
        experts,
        out_features,
        in_features,
        bits=bits,
        group_size=group_size,
        mode=mode,
        bias=with_bias,
    )
    model = _switch_model(switch)
    x = FakeArray(np.ones((2, in_features), dtype=np.float32), "float32")
    indices = FakeArray(np.asarray([0, 2], dtype=np.int32), "int32")
    package = compile_mlx_step_trace(
        model,
        [x, indices],
        output_dir=tmp_path / f"trace-{mode}-{bits}-{with_bias}",
        mx=FakeMx(),
    )
    assert validate_package(package, check_payloads=True) == []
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
    assert spec is not None
    assert spec.logical_shape == (experts, out_features, in_features)
    assert spec.granularity == "per_group"
    assert spec.axis == 2
    assert spec.group_size == group_size
    scales_value = package.graph.value(spec.scale_value_id)
    assert scales_value.qualified_name == "layers.0.switch.scales"
    assert scales_value.shape == (experts, out_features, in_features // group_size)
    if mode == "affine":
        scheme = f"mlx-affine-uint{bits}/v1"
        storage = {4: "uint4", 3: "uint8"}[bits]
        assert spec.scheme == scheme
        assert spec.storage_dtype == storage
        assert weight_value.dtype == storage
        assert spec.bias_value_id is not None
        assert spec.global_scale_value_id is None
        assert scales_value.dtype == "float32"
        biases_value = package.graph.value(spec.bias_value_id)
        assert biases_value.qualified_name == "layers.0.switch.biases"
        assert biases_value.shape == scales_value.shape
        assert biases_value.dtype == "float32"
    else:
        scheme = f"mlx-{mode}/v1"
        storage = MLX_MICROSCALING_SCHEMES[scheme]
        scale_dtype = MLX_MICROSCALING_SCALE_DTYPES[scheme]
        assert spec.scheme == scheme
        assert spec.storage_dtype == storage
        assert weight_value.dtype == storage
        assert spec.bias_value_id is None
        assert spec.global_scale_value_id is None
        assert scales_value.dtype == scale_dtype
        scales_view = codec.read(
            package.tensor_payload_path(scales_value.capture.payload)
        )
        assert scales_view.data.dtype == np.dtype("uint8")
        assert np.array_equal(scales_view.data, switch.scale_bytes)
        weight_view = codec.read(
            package.tensor_payload_path(weight_value.capture.payload)
        )
        assert np.array_equal(weight_view.data, switch.codes)
    if with_bias:
        assert "bias" in op.keyword_args
        bias_value = package.graph.value(op.keyword_args["bias"].value_id)
        assert bias_value.qualified_name == "layers.0.switch.bias"
        assert bias_value.shape == (experts, out_features)
        assert bias_value.dtype == "float32"
    else:
        assert "bias" not in op.keyword_args
    names = [region.name for region in package.regions]
    assert "WholeModel@step" in names
    assert "TransformerBlock@layers.0" in names
    assert "QuantizedSwitchLinear@layers.0.switch" in names
    assert switch.forward_calls == 1


def test_quantized_switch_linear_nvfp4_global_scale_trace(tmp_path) -> None:
    switch = QuantizedSwitchLinear(
        3,
        4,
        64,
        bits=4,
        group_size=16,
        mode="nvfp4",
        bias=True,
        global_scale=-1.5,
    )
    model = _switch_model(switch)
    x = FakeArray(np.ones((2, 64), dtype=np.float32), "float32")
    indices = FakeArray(np.asarray([0, 2], dtype=np.int32), "int32")
    package = compile_mlx_step_trace(
        model, [x, indices], output_dir=tmp_path / "trace", mx=FakeMx()
    )
    assert validate_package(package, check_payloads=True) == []
    op = next(op for op in package.graph.operators if op.op == "QuantizedSwitchLinear")
    weight_value = package.graph.value(op.positional_args[2].value_id)
    spec = weight_value.quantization
    assert spec.global_scale_value_id is not None
    assert spec.global_scale_value_id not in (spec.scale_value_id, weight_value.id)
    assert spec.dependencies == (spec.scale_value_id, spec.global_scale_value_id)
    global_value = package.graph.value(spec.global_scale_value_id)
    assert global_value.qualified_name == "layers.0.switch.global_scale"
    assert global_value.dtype == "float32"
    assert global_value.shape == ()
    global_view = codec.read(
        package.tensor_payload_path(global_value.capture.payload)
    )
    assert np.array_equal(
        global_view.data, np.asarray(-1.5, dtype=np.float32)
    )


@pytest.mark.parametrize(
    "mode,bits,group_size,match",
    [
        ("mxfp4", 8, 32, "requires bits 4"),
        ("mxfp4", 4, 16, "requires group_size 32"),
        ("mxfp8", 4, 32, "requires bits 8"),
        ("mxfp8", 8, 16, "requires group_size 32"),
        ("nvfp4", 8, 16, "requires bits 4"),
        ("nvfp4", 4, 32, "requires group_size 16"),
    ],
)
def test_microscaling_leaf_rejects_mismatched_bits_or_group_size(
    tmp_path, mode, bits, group_size, match
) -> None:
    model, x = _single_microscaling_model(mode, bits, group_size)
    with pytest.raises(HierarchicalTraceError, match=match):
        compile_mlx_step_trace(
            model, x, output_dir=tmp_path / "trace", mx=FakeMx()
        )


@pytest.mark.parametrize("mode,bits,group_size", MICROSCALING_CASES)
def test_microscaling_leaf_rejects_tensor_biases(
    tmp_path, mode, bits, group_size
) -> None:
    model, x = _single_microscaling_model(mode, bits, group_size)
    model.proj.biases = FakeArray(
        np.zeros((4, 64 // group_size), dtype=np.float32), "float32"
    )
    with pytest.raises(HierarchicalTraceError, match="biases to be absent or None"):
        compile_mlx_step_trace(
            model, x, output_dir=tmp_path / "trace", mx=FakeMx()
        )


@pytest.mark.parametrize(
    "attribute,match",
    [
        ("weight", "missing or non-tensor weight"),
        ("scales", "missing or non-tensor scales"),
    ],
)
def test_microscaling_leaf_rejects_missing_weight_or_scales(
    tmp_path, attribute, match
) -> None:
    model, x = _single_microscaling_model("mxfp4", 4, 32)
    setattr(model.proj, attribute, None)
    with pytest.raises(HierarchicalTraceError, match=match):
        compile_mlx_step_trace(
            model, x, output_dir=tmp_path / "trace", mx=FakeMx()
        )


def test_microscaling_leaf_rejects_non_uint32_weight(tmp_path) -> None:
    model, x = _single_microscaling_model("mxfp4", 4, 32)
    model.proj.weight = FakeArray(
        np.zeros((4, 64), dtype=np.float32), "float32"
    )
    with pytest.raises(
        HierarchicalTraceError, match="packed weight dtype must be uint32"
    ):
        compile_mlx_step_trace(
            model, x, output_dir=tmp_path / "trace", mx=FakeMx()
        )


@pytest.mark.parametrize(
    "scales_value,match",
    [
        (
            FakeArray(np.zeros((4, 2), dtype=np.float32), "float32"),
            "scales dtype must be uint8",
        ),
        (
            FakeArray(np.zeros((4, 3), dtype=np.uint8), "uint8"),
            "scales shape",
        ),
        (
            FakeArray(np.zeros((2, 2), dtype=np.uint8), "uint8"),
            "scales shape",
        ),
    ],
)
def test_microscaling_leaf_rejects_invalid_scales(
    tmp_path, scales_value, match
) -> None:
    model, x = _single_microscaling_model("mxfp4", 4, 32)
    model.proj.scales = scales_value
    with pytest.raises(HierarchicalTraceError, match=match):
        compile_mlx_step_trace(
            model, x, output_dir=tmp_path / "trace", mx=FakeMx()
        )


@pytest.mark.parametrize("mode,bits,group_size", [("mxfp4", 4, 32), ("mxfp8", 8, 32)])
def test_microscaling_leaf_rejects_e8m0_0xff(
    tmp_path, mode, bits, group_size
) -> None:
    model, x = _single_microscaling_model(mode, bits, group_size)
    scale_bytes = model.proj.scale_bytes.copy()
    scale_bytes[0, 0] = 0xFF
    model.proj.scales = FakeArray(scale_bytes, "uint8")
    with pytest.raises(HierarchicalTraceError, match="E8M0 scale byte 0xFF"):
        compile_mlx_step_trace(
            model, x, output_dir=tmp_path / "trace", mx=FakeMx()
        )


@pytest.mark.parametrize("bad_byte", [0x7F, 0xFF])
def test_microscaling_leaf_rejects_nvfp4_fp8_nan_scales(
    tmp_path, bad_byte
) -> None:
    model, x = _single_microscaling_model("nvfp4", 4, 16)
    scale_bytes = model.proj.scale_bytes.copy()
    scale_bytes[0, 0] = bad_byte
    model.proj.scales = FakeArray(scale_bytes, "uint8")
    with pytest.raises(HierarchicalTraceError, match="FP8 E4M3 NaN bytes"):
        compile_mlx_step_trace(
            model, x, output_dir=tmp_path / "trace", mx=FakeMx()
        )


@pytest.mark.parametrize("bad_byte", [0x7F, 0xFF])
def test_microscaling_leaf_rejects_mxfp8_nan_codes(
    tmp_path, bad_byte
) -> None:
    model, x = _single_microscaling_model("mxfp8", 8, 32)
    bad_codes = model.proj.codes.copy()
    bad_codes[0, 0] = bad_byte
    model.proj.weight = FakeArray(_pack_mlx_codes(bad_codes, 8), "uint32")
    with pytest.raises(
        HierarchicalTraceError,
        match="mxfp8 weight codes must not contain FP8 E4M3 NaN bytes",
    ):
        compile_mlx_step_trace(
            model, x, output_dir=tmp_path / "trace", mx=FakeMx()
        )


@pytest.mark.parametrize("mode,bits,group_size", [("mxfp4", 4, 32), ("mxfp8", 8, 32)])
def test_microscaling_leaf_rejects_global_scale_outside_nvfp4(
    tmp_path, mode, bits, group_size
) -> None:
    model, x = _single_microscaling_model(mode, bits, group_size)
    model.proj.global_scale = FakeArray(
        np.asarray(1.0, dtype=np.float32), "float32"
    )
    with pytest.raises(
        HierarchicalTraceError,
        match="global_scale is only supported for nvfp4",
    ):
        compile_mlx_step_trace(
            model, x, output_dir=tmp_path / "trace", mx=FakeMx()
        )


@pytest.mark.parametrize(
    "global_scale,match",
    [
        (
            FakeArray(np.asarray(1.0, dtype=np.float16), "float16"),
            "global_scale dtype must be float32",
        ),
        (
            FakeArray(np.asarray(1, dtype=np.uint8), "uint8"),
            "global_scale dtype must be float32",
        ),
        (
            FakeArray(np.asarray([1.0], dtype=np.float32), "float32"),
            r"global_scale shape must be \(\)",
        ),
        (
            FakeArray(np.asarray([1.0, 2.0], dtype=np.float32), "float32"),
            r"global_scale shape must be \(\)",
        ),
        (
            FakeArray(np.asarray(np.nan, dtype=np.float32), "float32"),
            "global_scale must be finite",
        ),
        (
            FakeArray(np.asarray(np.inf, dtype=np.float32), "float32"),
            "global_scale must be finite",
        ),
    ],
)
def test_microscaling_leaf_rejects_invalid_nvfp4_global_scale(
    tmp_path, global_scale, match
) -> None:
    model, x = _single_microscaling_model("nvfp4", 4, 16)
    model.proj.global_scale = global_scale
    with pytest.raises(HierarchicalTraceError, match=match):
        compile_mlx_step_trace(
            model, x, output_dir=tmp_path / "trace", mx=FakeMx()
        )


@pytest.mark.parametrize("use_as_linear", [False, True])
def test_microscaling_quantized_embedding_rejected(
    tmp_path, use_as_linear
) -> None:
    class QuantizedEmbedding(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.bits = 4
            self.group_size = 32
            self.mode = "mxfp4"
            rng = np.random.default_rng(5)
            logical = rng.integers(0, 16, size=(8, 64)).astype(np.uint8)
            self.weight = FakeArray(_pack_mlx_codes(logical, 4), "uint32")
            self.scales = FakeArray(
                np.full((8, 2), 127, dtype=np.uint8), "uint8"
            )
            self.biases = None

        def __call__(self, indices):
            rows = int(np.asarray(indices).shape[0])
            return FakeArray(np.zeros((rows, 64), dtype=np.float32), "float32")

        def as_linear(self, hidden):
            shape = (*np.asarray(hidden).shape[:-1], 8)
            return FakeArray(np.zeros(shape, dtype=np.float32), "float32")

    embed = QuantizedEmbedding()

    class Model(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = self.register("embed_tokens", embed)

        def __call__(self, x):
            if use_as_linear:
                return self.embed_tokens.as_linear(x)
            return self.embed_tokens(x)

    if use_as_linear:
        x = FakeArray(np.zeros((2, 64), dtype=np.float32), "float32")
    else:
        x = FakeArray(np.asarray([0, 1], dtype=np.int32), "int32")
    with pytest.raises(
        HierarchicalTraceError,
        match="only supported for QuantizedLinear and QuantizedSwitchLinear",
    ):
        compile_mlx_step_trace(
            Model(), x, output_dir=tmp_path / "trace", mx=FakeMx()
        )


def test_microscaling_quantized_linear_rejects_3d_weight(tmp_path) -> None:
    model, x = _single_microscaling_model("mxfp4", 4, 32)
    logical = np.zeros((2, 4, 64), dtype=np.uint8)
    model.proj.weight = FakeArray(_pack_mlx_codes(logical, 4), "uint32")
    model.proj.scales = FakeArray(
        np.full((2, 4, 2), 127, dtype=np.uint8), "uint8"
    )
    with pytest.raises(HierarchicalTraceError, match=r"rank 2 \(2D\)"):
        compile_mlx_step_trace(
            model, x, output_dir=tmp_path / "trace", mx=FakeMx()
        )


def test_microscaling_quantized_switch_linear_rejects_2d_weight(tmp_path) -> None:
    switch = QuantizedSwitchLinear(3, 4, 64, bits=4, group_size=32, mode="mxfp4")
    switch.weight = FakeArray(
        _pack_mlx_codes(np.zeros((4, 64), dtype=np.uint8), 4), "uint32"
    )
    switch.scales = FakeArray(np.full((4, 2), 127, dtype=np.uint8), "uint8")
    model = _switch_model(switch)
    x = FakeArray(np.ones((2, 64), dtype=np.float32), "float32")
    indices = FakeArray(np.asarray([0, 2], dtype=np.int32), "int32")
    with pytest.raises(HierarchicalTraceError, match=r"rank 3 \(3D\)"):
        compile_mlx_step_trace(
            model, [x, indices], output_dir=tmp_path / "trace", mx=FakeMx()
        )


def test_unknown_multi_input_microscaling_module_fails_closed(tmp_path) -> None:
    class UnknownMoEQuant(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.bits = 4
            self.group_size = 32
            self.mode = "mxfp4"
            rng = np.random.default_rng(11)
            logical = rng.integers(0, 16, size=(4, 64)).astype(np.uint8)
            self.weight = FakeArray(_pack_mlx_codes(logical, 4), "uint32")
            self.scales = FakeArray(
                np.full((4, 2), 127, dtype=np.uint8), "uint8"
            )
            self.biases = None
            self.forward_calls = 0

        def __call__(self, x, indices):
            self.forward_calls += 1
            return FakeArray(np.asarray(x, dtype=np.float32), "float32")

    switch = UnknownMoEQuant()

    class Model(FakeModule):
        def __init__(self) -> None:
            super().__init__()
            self.switch = self.register("switch", switch)

        def __call__(self, x, indices):
            return self.switch(x, indices)

    x = FakeArray(np.ones((2, 64), dtype=np.float32), "float32")
    indices = FakeArray(np.asarray([0, 1], dtype=np.int32), "int32")
    with pytest.raises(HierarchicalTraceError, match="multi-input") as excinfo:
        compile_mlx_step_trace(
            Model(),
            [x, indices],
            output_dir=tmp_path / "trace",
            mx=FakeMx(),
        )
    message = str(excinfo.value)
    assert "2 tensor inputs" in message
    assert "QuantizedSwitchLinear" in message
    assert switch.forward_calls == 1
