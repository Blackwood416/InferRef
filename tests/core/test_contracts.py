"""Executable contract registry: roles, validators, and per-contract needs."""

from __future__ import annotations

import json
import warnings

# The shim intentionally emits DeprecationWarning; this module exists to prove
# the shim still works, so the warning is suppressed here (keeps `-W error`
# and filterwarnings=error runs green). The filter must be installed before
# the import below because the warning fires at import time.
warnings.filterwarnings(
    "ignore",
    message="inferref.testcase.contracts is deprecated",
    category=DeprecationWarning,
)

import pytest

from inferref.cli.main import EXIT_OK, main
from inferref.quantization.spec import QuantizationSpec
from inferref.testcase.contracts import (
    EXECUTABLE_CONTRACTS,
    contract_boundary_issues,
    contract_input_issues,
    contract_requirements,
    get_contract,
)


def _tensor(shape: list[int], dtype: str = "float32") -> dict[str, object]:
    return {"shape": shape, "dtype": dtype, "stride": list(range(len(shape)))}


def _quantized(
    spec: QuantizationSpec, dtype: str | None = None
) -> dict[str, object]:
    record = _tensor(list(spec.logical_shape), dtype or spec.storage_dtype)
    record["quantization"] = spec.to_dict()
    return record


def _affine_int4() -> QuantizationSpec:
    return QuantizationSpec(
        logical_shape=(2, 4),
        scale_value_id=1,
        scheme="affine-int4/v1",
        storage_dtype="int4",
        granularity="per_axis",
        axis=0,
    )


def _nf4() -> QuantizationSpec:
    return QuantizationSpec(
        logical_shape=(2, 4),
        scale_value_id=1,
        codebook_value_id=2,
        scheme="nf4/v1",
        storage_dtype="uint4",
        codebook="bitsandbytes-nf4/v1",
        granularity="per_block",
        group_size=4,
        rounding="none",
        saturation="none",
    )


def _lut_q2(
    shape: tuple[int, ...] = (2, 4),
    *,
    granularity: str = "per_block",
    group_size: int = 4,
    codebook: str = "custom-q2/v1",
) -> QuantizationSpec:
    return QuantizationSpec(
        logical_shape=shape,
        scale_value_id=1,
        codebook_value_id=2,
        scheme="lut-q2/v1",
        storage_dtype="uint2",
        codebook=codebook,
        granularity=granularity,
        group_size=group_size,
        rounding="none",
        saturation="none",
    )


def _lut_q4() -> QuantizationSpec:
    return QuantizationSpec(
        logical_shape=(2, 4),
        scale_value_id=1,
        codebook_value_id=2,
        scheme="lut-q4/v1",
        storage_dtype="uint4",
        codebook="custom-q4/v1",
        granularity="per_block",
        group_size=4,
        rounding="none",
        saturation="none",
    )


def test_registry_covers_builtin_engine_contracts() -> None:
    assert {contract.id for contract in EXECUTABLE_CONTRACTS} == {
        "attention/sdpa-gqa/v1",
        "attention/sdpa-gqa-quant-kv/v1",
        "rmsnorm/last-dim/v1",
        "rope/rotate-half/v1",
        "kv-cache/append/v1",
        "kv-cache/indexed-update/v1",
        "kv-cache/quantized-append/v1",
        "linear/affine-int8/v1",
        "linear/affine-int8-bias/v1",
        "linear/affine-w4a16/v1",
        "linear/affine-w4a16-bf16/v1",
        "linear/lut-q2-w2a16/v1",
        "linear/lut-q2-w2a16-bf16/v1",
        "linear/mlx-affine-w2a16-bf16/v1",
        "linear/mlx-affine-w2a16/v1",
        "linear/mlx-affine-w3a16-bf16/v1",
        "linear/mlx-affine-w3a16/v1",
        "linear/mlx-affine-w4a16-bf16/v1",
        "linear/mlx-affine-w4a16/v1",
        "linear/mlx-affine-w5a16-bf16/v1",
        "linear/mlx-affine-w5a16/v1",
        "linear/mlx-affine-w6a16-bf16/v1",
        "linear/mlx-affine-w6a16/v1",
        "linear/mlx-affine-w8a16-bf16/v1",
        "linear/mlx-affine-w8a16/v1",
        "linear/mlx-mxfp4-w4a16-bf16/v1",
        "linear/mlx-mxfp4-w4a16/v1",
        "linear/mlx-mxfp8-w8a16-bf16/v1",
        "linear/mlx-mxfp8-w8a16/v1",
        "linear/mlx-nvfp4-w4a16-bf16/v1",
        "linear/mlx-nvfp4-w4a16/v1",
        "linear/nf4-w4a16/v1",
        "linear/nf4-w4a16-bf16/v1",
        "linear/scaled-fp8/v1",
        "linear/w8a8-int32-accum-bias/v1",
        "linear/w8a8-int32-accum/v1",
        "moe/mlx-switch-linear-affine-w2a16-bf16/v1",
        "moe/mlx-switch-linear-affine-w2a16/v1",
        "moe/mlx-switch-linear-affine-w3a16-bf16/v1",
        "moe/mlx-switch-linear-affine-w3a16/v1",
        "moe/mlx-switch-linear-affine-w4a16-bf16/v1",
        "moe/mlx-switch-linear-affine-w4a16/v1",
        "moe/mlx-switch-linear-affine-w5a16-bf16/v1",
        "moe/mlx-switch-linear-affine-w5a16/v1",
        "moe/mlx-switch-linear-affine-w6a16-bf16/v1",
        "moe/mlx-switch-linear-affine-w6a16/v1",
        "moe/mlx-switch-linear-affine-w8a16-bf16/v1",
        "moe/mlx-switch-linear-affine-w8a16/v1",
        "moe/mlx-switch-linear-mxfp4-w4a16-bf16/v1",
        "moe/mlx-switch-linear-mxfp4-w4a16/v1",
        "moe/mlx-switch-linear-mxfp8-w8a16-bf16/v1",
        "moe/mlx-switch-linear-mxfp8-w8a16/v1",
        "moe/mlx-switch-linear-nvfp4-w4a16-bf16/v1",
        "moe/mlx-switch-linear-nvfp4-w4a16/v1",
        "moe/topk-route-combine/v1",
        "recurrence/gated-deltanet/v1",
        "swiglu/mlp/v1",
    }
    assert get_contract("rmsnorm/last-dim/v1").inputs == ("x", "weight", "epsilon")
    assert get_contract("rmsnorm/last-dim/v1").outputs == ("y",)
    assert get_contract("rope/rotate-half/v1").inputs == (
        "query",
        "key",
        "cos",
        "sin",
    )
    assert get_contract("rope/rotate-half/v1").outputs == ("q_embed", "k_embed")
    assert get_contract("kv-cache/indexed-update/v1").inputs == (
        "cache",
        "update",
        "index",
    )
    assert get_contract("kv-cache/append/v1").inputs == ("cache", "update")
    assert get_contract("linear/affine-int8-bias/v1").inputs == ("x", "weight", "bias")
    assert get_contract("linear/w8a8-int32-accum/v1").inputs == ("x", "weight")
    assert get_contract("linear/w8a8-int32-accum/v1").outputs == ("y",)
    assert get_contract("swiglu/mlp/v1").inputs == (
        "x",
        "gate_weight",
        "up_weight",
        "down_weight",
    )
    assert get_contract("swiglu/mlp/v1").outputs == ("y",)
    assert get_contract("attention/sdpa-gqa/v1").inputs == ("query", "key", "value")
    assert get_contract("attention/sdpa-gqa/v1").outputs == ("attn_output",)
    assert get_contract("kv-cache/quantized-append/v1").inputs == (
        "cache_k_in",
        "cache_v_in",
        "new_k",
        "new_v",
        "position",
    )
    assert get_contract("kv-cache/quantized-append/v1").outputs == (
        "cache_k_out",
        "cache_v_out",
    )
    assert get_contract("attention/sdpa-gqa-quant-kv/v1").inputs == (
        "query",
        "cache_k",
        "cache_v",
    )
    assert get_contract("attention/sdpa-gqa-quant-kv/v1").outputs == ("attn_output",)
    assert get_contract("moe/mlx-switch-linear-affine-w4a16/v1").inputs == (
        "x",
        "indices",
        "weight",
    )
    assert get_contract("moe/mlx-switch-linear-affine-w4a16/v1").outputs == ("y",)
    assert get_contract("moe/mlx-switch-linear-nvfp4-w4a16-bf16/v1").inputs == (
        "x",
        "indices",
        "weight",
    )
    assert get_contract("softmax/last-dim/v1") is None


def test_contract_list_cli_reports_new_0_12_ids(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["contract", "list", "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    ids = {entry["id"] for entry in payload["contracts"]}
    assert {
        "linear/affine-int8-bias/v1",
        "linear/affine-w4a16-bf16/v1",
        "linear/nf4-w4a16-bf16/v1",
        "linear/scaled-fp8/v1",
        "linear/w8a8-int32-accum-bias/v1",
        "linear/w8a8-int32-accum/v1",
        "swiglu/mlp/v1",
        "attention/sdpa-gqa/v1",
    } <= ids
    assert all(entry["source"] == "builtin" for entry in payload["contracts"])


def test_rmsnorm_validator_accepts_and_rejects_shapes() -> None:
    valid = {
        "x": _tensor([2, 3, 64]),
        "weight": _tensor([64]),
        "epsilon": _tensor([1]),
    }
    assert contract_input_issues("rmsnorm/last-dim/v1", valid) == []
    assert contract_input_issues(
        "rmsnorm/last-dim/v1",
        {"x": _tensor([2, 3, 64]), "weight": _tensor([32]), "epsilon": _tensor([1])},
    )
    assert contract_input_issues(
        "rmsnorm/last-dim/v1",
        {"x": _tensor([2, 3, 0]), "weight": _tensor([0]), "epsilon": _tensor([1])},
    )
    assert contract_input_issues(
        "rmsnorm/last-dim/v1",
        {"x": _tensor([2, 3, 64]), "weight": _tensor([64]), "epsilon": _tensor([0])},
    )
    assert contract_input_issues(
        "rmsnorm/last-dim/v1",
        {"x": _tensor([2, 3, 64]), "weight": _tensor([64]), "epsilon": _tensor([2])},
    )


def test_rope_validator_enforces_even_last_dim_and_cos_sin_contract() -> None:
    valid = {
        "query": _tensor([1, 4, 8]),
        "key": _tensor([1, 4, 8]),
        "cos": _tensor([4, 8]),
        "sin": _tensor([4, 8]),
    }
    assert contract_input_issues("rope/rotate-half/v1", valid) == []
    assert contract_input_issues(
        "rope/rotate-half/v1",
        {**valid, "query": _tensor([1, 4, 9])},
    )
    assert contract_input_issues(
        "rope/rotate-half/v1",
        {**valid, "cos": _tensor([4, 16])},
    )
    assert contract_input_issues(
        "rope/rotate-half/v1",
        {**valid, "sin": _tensor([4, 4])},
    )


def test_kv_validators_cover_indexed_and_append_roles() -> None:
    append = {"cache": _tensor([2, 4, 4, 8]), "update": _tensor([2, 4, 1, 8])}
    assert contract_input_issues("kv-cache/append/v1", append) == []
    indexed = {**append, "index": _tensor([1])}
    assert contract_input_issues("kv-cache/indexed-update/v1", indexed) == []
    assert contract_input_issues("kv-cache/indexed-update/v1", append)
    assert contract_input_issues(
        "kv-cache/append/v1",
        {"cache": _tensor([2, 4, 4, 8]), "update": _tensor([2, 4, 1, 16])},
    )
    assert contract_input_issues(
        "kv-cache/append/v1",
        {"cache": _tensor([2, 4, 0, 8]), "update": _tensor([2, 4, 1, 8])},
    )


def test_unknown_contract_has_no_registry_validation() -> None:
    assert contract_input_issues("softmax/last-dim/v1", {}) == ()


def test_boundary_requires_dtype_metadata_for_known_roles() -> None:
    inputs = {
        "x": {"shape": [2, 3, 64]},
        "weight": _tensor([64], dtype="float16"),
        "epsilon": _tensor([1], dtype="float32"),
    }
    outputs = {"y": _tensor([2, 3, 64], dtype="float16")}
    issues = contract_boundary_issues("rmsnorm/last-dim/v1", inputs, outputs)
    assert any("x must declare a non-empty dtype" in issue for issue in issues)

    outputs_missing = {"y": {"shape": [2, 3, 64]}}
    issues = contract_boundary_issues(
        "rmsnorm/last-dim/v1",
        {
            "x": _tensor([2, 3, 64], dtype="float16"),
            "weight": _tensor([64], dtype="float16"),
            "epsilon": _tensor([1], dtype="float32"),
        },
        outputs_missing,
    )
    assert any("y must declare a non-empty dtype" in issue for issue in issues)


def test_contract_requirements_are_role_scoped() -> None:
    manifest = {
        "inputs": [
            {"name": "query", "shape": [1, 4, 8], "dtype": "float16", "stride": []},
            {"name": "key", "shape": [1, 4, 8], "dtype": "float16", "stride": []},
            {"name": "cos", "shape": [4, 8], "dtype": "float32", "stride": []},
            {"name": "sin", "shape": [4, 8], "dtype": "float32", "stride": []},
            {"name": "other", "shape": [1, 999], "dtype": "bfloat16", "stride": []},
        ],
        "outputs": [
            {"name": "q_embed", "shape": [1, 4, 8], "dtype": "float16", "stride": []},
            {"name": "k_embed", "shape": [1, 4, 8], "dtype": "float16", "stride": []},
        ],
        "nodes": [],
    }
    requirements = contract_requirements(manifest, "rope/rotate-half/v1")
    assert requirements["dtypes"] == ["float16", "float32"]
    assert requirements["max_rank"] == 3
    assert "multiple_outputs" in requirements["features"]
    assert "bfloat16" not in requirements["dtypes"]


def test_contract_requirements_fallback_for_unknown_contract() -> None:
    manifest = {
        "inputs": [{"name": "x", "shape": [2, 3], "dtype": "float32", "stride": []}],
        "outputs": [{"name": "y", "shape": [2, 3], "dtype": "float32", "stride": []}],
        "nodes": [],
    }
    assert contract_requirements(manifest, "softmax/last-dim/v1") == {
        "dtypes": ["float32"],
        "max_rank": 2,
        "features": [],
    }


def test_rmsnorm_boundary_validates_output_shape_and_dtype() -> None:
    inputs = {
        "x": _tensor([2, 3, 64], dtype="float16"),
        "weight": _tensor([64], dtype="float16"),
        "epsilon": _tensor([1], dtype="float32"),
    }
    assert (
        contract_boundary_issues(
            "rmsnorm/last-dim/v1",
            inputs,
            {"y": _tensor([2, 3, 64], dtype="float16")},
        )
        == []
    )
    issues = contract_boundary_issues(
        "rmsnorm/last-dim/v1",
        inputs,
        {"y": _tensor([2, 64], dtype="float16")},
    )
    assert any("y.shape must equal x.shape" in issue for issue in issues)
    issues = contract_boundary_issues(
        "rmsnorm/last-dim/v1",
        inputs,
        {"y": _tensor([2, 3, 64], dtype="float32")},
    )
    assert any("y.dtype must equal x.dtype" in issue for issue in issues)


def test_rope_boundary_validates_both_output_branches() -> None:
    inputs = {
        "query": _tensor([1, 4, 8], dtype="float16"),
        "key": _tensor([1, 4, 8], dtype="float16"),
        "cos": _tensor([4, 8], dtype="float32"),
        "sin": _tensor([4, 8], dtype="float32"),
    }
    assert (
        contract_boundary_issues(
            "rope/rotate-half/v1",
            inputs,
            {
                "q_embed": _tensor([1, 4, 8], dtype="float16"),
                "k_embed": _tensor([1, 4, 8], dtype="float16"),
            },
        )
        == []
    )
    issues = contract_boundary_issues(
        "rope/rotate-half/v1",
        inputs,
        {
            "q_embed": _tensor([1, 4, 8], dtype="float16"),
            "k_embed": _tensor([1, 4, 4], dtype="float16"),
        },
    )
    assert any("k_embed.shape must equal key.shape" in issue for issue in issues)


def test_kv_boundary_validates_append_sequence_and_indexed_identity() -> None:
    append_inputs = {"cache": _tensor([2, 4, 4, 8]), "update": _tensor([2, 4, 1, 8])}
    assert (
        contract_boundary_issues(
            "kv-cache/append/v1",
            append_inputs,
            {"cache_out": _tensor([2, 4, 5, 8])},
        )
        == []
    )
    issues = contract_boundary_issues(
        "kv-cache/append/v1",
        append_inputs,
        {"cache_out": _tensor([2, 4, 4, 8])},
    )
    assert any("cache_out sequence length" in issue for issue in issues)

    indexed_inputs = {
        "cache": _tensor([2, 4, 4, 8]),
        "update": _tensor([2, 4, 1, 8]),
        "index": _tensor([1]),
    }
    assert (
        contract_boundary_issues(
            "kv-cache/indexed-update/v1",
            indexed_inputs,
            {"cache_out": _tensor([2, 4, 4, 8])},
        )
        == []
    )
    issues = contract_boundary_issues(
        "kv-cache/indexed-update/v1",
        indexed_inputs,
        {"cache_out": _tensor([2, 4, 5, 8])},
    )
    assert any("cache_out.shape must equal cache.shape" in issue for issue in issues)


def test_kv_boundary_requires_matching_dtypes() -> None:
    append_inputs = {
        "cache": _tensor([2, 4, 4, 8], dtype="float32"),
        "update": _tensor([2, 4, 1, 8], dtype="float16"),
    }
    issues = contract_boundary_issues(
        "kv-cache/append/v1",
        append_inputs,
        {"cache_out": _tensor([2, 4, 5, 8], dtype="float32")},
    )
    assert any("dtypes must match" in issue for issue in issues)

    indexed_inputs = {
        "cache": _tensor([2, 4, 4, 8], dtype="float32"),
        "update": _tensor([2, 4, 1, 8], dtype="float32"),
        "index": _tensor([1]),
    }
    issues = contract_boundary_issues(
        "kv-cache/indexed-update/v1",
        indexed_inputs,
        {"cache_out": _tensor([2, 4, 4, 8], dtype="float16")},
    )
    assert any("dtypes must match" in issue for issue in issues)


def test_affine_int8_bias_validator_requires_float32_bias_of_out_features() -> None:
    spec = QuantizationSpec(logical_shape=(3, 4), scale_value_id=1)
    inputs = {
        "x": _tensor([2, 4]),
        "weight": _quantized(spec, "int8"),
        "bias": _tensor([3]),
    }
    assert contract_input_issues("linear/affine-int8-bias/v1", inputs) == []
    assert (
        contract_boundary_issues(
            "linear/affine-int8-bias/v1", inputs, {"y": _tensor([2, 3])}
        )
        == []
    )

    missing_bias = {name: record for name, record in inputs.items() if name != "bias"}
    assert any(
        "bias must be an ordinary float32 tensor" in issue
        for issue in contract_input_issues("linear/affine-int8-bias/v1", missing_bias)
    )
    for bias in (
        _tensor([3], "float16"),
        {**_tensor([3]), "quantization": spec.to_dict()},
    ):
        assert any(
            "bias must be an ordinary float32 tensor" in issue
            for issue in contract_input_issues(
                "linear/affine-int8-bias/v1", {**inputs, "bias": bias}
            )
        )
    assert any(
        "bias must have rank 1" in issue
        for issue in contract_input_issues(
            "linear/affine-int8-bias/v1", {**inputs, "bias": _tensor([3, 1])}
        )
    )
    assert any(
        "bias length must equal weight out_features" in issue
        for issue in contract_input_issues(
            "linear/affine-int8-bias/v1", {**inputs, "bias": _tensor([2])}
        )
    )
    assert any(
        "y must be an ordinary float32 tensor" in issue
        for issue in contract_boundary_issues(
            "linear/affine-int8-bias/v1", inputs, {"y": _tensor([2, 3], "float16")}
        )
    )
    assert any(
        "y shape must equal" in issue
        for issue in contract_boundary_issues(
            "linear/affine-int8-bias/v1", inputs, {"y": _tensor([3])}
        )
    )


@pytest.mark.parametrize(
    "spec",
    [
        QuantizationSpec(
            logical_shape=(3, 4), scale_value_id=1, granularity="per_axis", axis=0
        ),
        QuantizationSpec(
            logical_shape=(3, 4),
            scale_value_id=1,
            granularity="per_group",
            axis=1,
            group_size=2,
        ),
    ],
    ids=["per-axis", "per-group"],
)
def test_affine_int8_bias_accepts_per_axis_and_per_group_weights(
    spec: QuantizationSpec,
) -> None:
    inputs = {
        "x": _tensor([2, 4]),
        "weight": _quantized(spec, "int8"),
        "bias": _tensor([3]),
    }
    assert contract_input_issues("linear/affine-int8-bias/v1", inputs) == []
    assert (
        contract_boundary_issues(
            "linear/affine-int8-bias/v1", inputs, {"y": _tensor([2, 3])}
        )
        == []
    )


def test_affine_int8_bias_contract_is_the_biasless_contract_plus_bias() -> None:
    spec = QuantizationSpec(logical_shape=(3, 4), scale_value_id=1)
    without_bias = {"x": _tensor([2, 4]), "weight": _quantized(spec, "int8")}
    with_bias = {**without_bias, "bias": _tensor([3])}
    outputs = {"y": _tensor([2, 3])}
    assert contract_input_issues("linear/affine-int8/v1", without_bias) == []
    assert contract_boundary_issues("linear/affine-int8/v1", without_bias, outputs) == []
    assert contract_input_issues("linear/affine-int8-bias/v1", with_bias) == []
    assert contract_boundary_issues("linear/affine-int8-bias/v1", with_bias, outputs) == []
    # The bias profile requires bias; it is not interchangeable with the
    # biasless profile for a testcase that carries no bias tensor.
    assert any(
        "bias" in issue
        for issue in contract_input_issues("linear/affine-int8-bias/v1", without_bias)
    )


@pytest.mark.parametrize(
    ("contract_id", "spec"),
    [
        ("linear/affine-w4a16-bf16/v1", _affine_int4()),
        ("linear/nf4-w4a16-bf16/v1", _nf4()),
    ],
)
def test_bf16_w4a16_validator_accepts_bfloat16_and_rejects_float16(
    contract_id: str, spec: QuantizationSpec
) -> None:
    inputs = {"x": _tensor([1, 4], "bfloat16"), "weight": _quantized(spec)}
    assert contract_input_issues(contract_id, inputs) == []
    outputs = {"y": _tensor([1, 2], "bfloat16")}
    assert contract_boundary_issues(contract_id, inputs, outputs) == []

    float16_io = {"x": _tensor([1, 4], "float16"), "weight": _quantized(spec)}
    assert any(
        "x must be ordinary bfloat16" in issue
        for issue in contract_input_issues(contract_id, float16_io)
    )
    assert any(
        "y must be ordinary bfloat16" in issue
        for issue in contract_boundary_issues(contract_id, inputs, {"y": _tensor([1, 2], "float16")})
    )
    assert any(
        "x last dimension must equal weight in_features" in issue
        for issue in contract_input_issues(
            contract_id, {"x": _tensor([1, 5], "bfloat16"), "weight": _quantized(spec)}
        )
    )
    assert any(
        "y shape must equal" in issue
        for issue in contract_boundary_issues(contract_id, inputs, {"y": _tensor([1, 3], "bfloat16")})
    )


@pytest.mark.parametrize(
    ("contract_id", "wrong_spec", "message"),
    [
        ("linear/affine-w4a16-bf16/v1", _nf4(), "weight must be affine INT4/UINT4"),
        ("linear/nf4-w4a16-bf16/v1", _affine_int4(), "weight must be NF4"),
    ],
)
def test_bf16_w4a16_validator_rejects_the_other_weight_family(
    contract_id: str, wrong_spec: QuantizationSpec, message: str
) -> None:
    issues = contract_input_issues(
        contract_id, {"x": _tensor([1, 4], "bfloat16"), "weight": _quantized(wrong_spec)}
    )
    assert any(message in issue for issue in issues)


def test_existing_float16_contracts_still_reject_bfloat16_activations() -> None:
    for contract_id, spec in (
        ("linear/affine-w4a16/v1", _affine_int4()),
        ("linear/nf4-w4a16/v1", _nf4()),
    ):
        issues = contract_input_issues(
            contract_id, {"x": _tensor([1, 4], "bfloat16"), "weight": _quantized(spec)}
        )
        assert any("float16" in issue for issue in issues)


@pytest.mark.parametrize(
    ("contract_id", "spec"),
    [
        ("linear/affine-w4a16-bf16/v1", _affine_int4()),
        ("linear/nf4-w4a16-bf16/v1", _nf4()),
    ],
)
def test_bf16_w4a16_validator_rejects_a_quantized_activation(
    contract_id: str, spec: QuantizationSpec
) -> None:
    activation = QuantizationSpec(logical_shape=(1, 4), scale_value_id=9)
    inputs = {
        "x": {**_tensor([1, 4], "bfloat16"), "quantization": activation.to_dict()},
        "weight": _quantized(spec),
    }
    assert any(
        "x must be ordinary bfloat16" in issue
        for issue in contract_input_issues(contract_id, inputs)
    )


def _swiglu_boundary() -> dict[str, dict[str, object]]:
    return {
        "x": _tensor([2, 3, 8], "float16"),
        "gate_weight": _tensor([16, 8], "float16"),
        "up_weight": _tensor([16, 8], "float16"),
        "down_weight": _tensor([8, 16], "float16"),
    }


def test_swiglu_validator_accepts_a_consistent_mlp() -> None:
    inputs = _swiglu_boundary()
    assert contract_input_issues("swiglu/mlp/v1", inputs) == []
    assert (
        contract_boundary_issues(
            "swiglu/mlp/v1", inputs, {"y": _tensor([2, 3, 8], "float16")}
        )
        == []
    )


def test_swiglu_validator_rejects_inconsistent_shapes_dtypes_and_outputs() -> None:
    inputs = _swiglu_boundary()
    cases = [
        ({"up_weight": _tensor([32, 8], "float16")}, "gate_weight and up_weight shapes must match"),
        ({"x": _tensor([2, 3, 7], "float16")}, "x last dimension must equal gate_weight in_features"),
        ({"down_weight": _tensor([16, 8], "float16")}, "down_weight shape must be [hidden_size, intermediate_size]"),
        ({"gate_weight": _tensor([16, 8, 1], "float16")}, "gate_weight must be a non-empty rank-2 tensor"),
        (
            {"down_weight": {**_tensor([8, 16], "float16"), "quantization": {}}},
            "down_weight has an invalid quantization descriptor",
        ),
        ({"up_weight": _tensor([16, 8], "float32")}, "dtypes must match"),
    ]
    for overrides, message in cases:
        issues = contract_input_issues("swiglu/mlp/v1", {**inputs, **overrides})
        assert any(message in issue for issue in issues), (overrides, issues)

    for outputs, message in (
        ({"y": _tensor([3, 8], "float16")}, "y.shape must equal x.shape"),
        ({"y": _tensor([2, 3, 8], "float32")}, "y.dtype must equal x.dtype"),
    ):
        issues = contract_boundary_issues("swiglu/mlp/v1", inputs, outputs)
        assert any(message in issue for issue in issues), (outputs, issues)


def test_swiglu_validator_accepts_quantized_weights_by_logical_shape() -> None:
    inputs = _swiglu_boundary()
    # The record dtype of a quantized weight is its storage dtype (int8 here),
    # so only the descriptor's logical shape joins the shape checks and the
    # storage dtype is exempt from the activation dtype agreement.
    quantized_down = QuantizationSpec(logical_shape=(8, 16), scale_value_id=5)
    inputs["down_weight"] = _quantized(quantized_down, "int8")
    assert contract_input_issues("swiglu/mlp/v1", inputs) == []
    assert (
        contract_boundary_issues(
            "swiglu/mlp/v1", inputs, {"y": _tensor([2, 3, 8], "float16")}
        )
        == []
    )

    wrong_down = QuantizationSpec(logical_shape=(16, 8), scale_value_id=5)
    inputs["down_weight"] = _quantized(wrong_down, "int8")
    assert any(
        "down_weight shape must be [hidden_size, intermediate_size]" in issue
        for issue in contract_input_issues("swiglu/mlp/v1", inputs)
    )


def test_swiglu_validator_rejects_an_absent_or_shape_less_y() -> None:
    inputs = _swiglu_boundary()
    for outputs in ({}, {"y": {}}):
        issues = contract_boundary_issues("swiglu/mlp/v1", inputs, outputs)
        assert any("y must be a non-empty tensor" in issue for issue in issues), (
            outputs,
            issues,
        )


def _sdpa_inputs(kv_heads: int) -> dict[str, dict[str, object]]:
    return {
        "query": _tensor([2, 8, 5, 4], "float16"),
        "key": _tensor([2, kv_heads, 7, 4], "float16"),
        "value": _tensor([2, kv_heads, 7, 4], "float16"),
    }


@pytest.mark.parametrize("kv_heads", [8, 2, 1])
def test_sdpa_validator_accepts_mha_gqa_and_mqa(kv_heads: int) -> None:
    inputs = _sdpa_inputs(kv_heads)
    assert contract_input_issues("attention/sdpa-gqa/v1", inputs) == []
    assert (
        contract_boundary_issues(
            "attention/sdpa-gqa/v1", inputs, {"attn_output": _tensor([2, 8, 5, 4], "float16")}
        )
        == []
    )


def test_sdpa_validator_accepts_cross_attention_sequence_lengths() -> None:
    # seq_q != seq_kv is ordinary cross-attention, not a GQA violation.
    inputs = {
        "query": _tensor([2, 8, 3, 4], "float16"),
        "key": _tensor([2, 2, 11, 4], "float16"),
        "value": _tensor([2, 2, 11, 4], "float16"),
    }
    assert contract_input_issues("attention/sdpa-gqa/v1", inputs) == []
    assert (
        contract_boundary_issues(
            "attention/sdpa-gqa/v1",
            inputs,
            {"attn_output": _tensor([2, 8, 3, 4], "float16")},
        )
        == []
    )


def test_sdpa_validator_rejects_kv_heads_above_query_heads() -> None:
    issues = contract_input_issues("attention/sdpa-gqa/v1", _sdpa_inputs(16))
    assert any(
        "query heads must be a multiple of key/value kv_heads" in issue
        for issue in issues
    )


def test_sdpa_validator_rejects_bad_grouping_ranks_and_dtypes() -> None:
    cases = [
        (_sdpa_inputs(3), "query heads must be a multiple of key/value kv_heads"),
        (
            {
                "key": _tensor([2, 2, 7, 8], "float16"),
                "value": _tensor([2, 2, 7, 8], "float16"),
            },
            "head dimensions must match",
        ),
        (
            {
                "key": _tensor([2, 2, 7, 4], "float16"),
                "value": _tensor([2, 2, 6, 4], "float16"),
            },
            "key and value shapes must match",
        ),
        (
            {
                "key": _tensor([3, 2, 7, 4], "float16"),
                "value": _tensor([3, 2, 7, 4], "float16"),
            },
            "batch dimensions must match",
        ),
        ({"query": _tensor([8, 5, 4], "float16")}, "query must be a non-empty rank-4"),
        ({"value": _tensor([2, 2, 7], "float16")}, "value must be a non-empty rank-4"),
        (
            {
                "key": _tensor([2, 2, 7, 4], "float32"),
                "value": _tensor([2, 2, 7, 4], "float32"),
            },
            "dtypes must match",
        ),
    ]
    for overrides, message in cases:
        issues = contract_input_issues(
            "attention/sdpa-gqa/v1", {**_sdpa_inputs(2), **overrides}
        )
        assert any(message in issue for issue in issues), (overrides, issues)

    inputs = _sdpa_inputs(2)
    for outputs, message in (
        (
            {"attn_output": _tensor([2, 8, 5], "float16")},
            "attn_output must be a non-empty rank-4",
        ),
        (
            {"attn_output": _tensor([2, 8, 6, 4], "float16")},
            "attn_output.shape must equal query.shape",
        ),
        (
            {"attn_output": _tensor([2, 8, 5, 4], "float32")},
            "attn_output.dtype must equal query.dtype",
        ),
    ):
        issues = contract_boundary_issues("attention/sdpa-gqa/v1", inputs, outputs)
        assert any(message in issue for issue in issues), (outputs, issues)


def _kv_spec(
    logical_shape: tuple[int, ...] = (1, 2, 4, 8),
    *,
    scheme: str = "affine-int8/v1",
    granularity: str = "per_tensor",
    axis: int | None = None,
    group_size: int | None = None,
    zero_point_value_id: int | None = None,
) -> QuantizationSpec:
    storage = "float8_e4m3fn" if scheme == "scaled-fp8-e4m3fn/v1" else "int8"
    return QuantizationSpec(
        logical_shape=logical_shape,
        scale_value_id=1,
        zero_point_value_id=zero_point_value_id,
        scheme=scheme,
        storage_dtype=storage,
        granularity=granularity,
        axis=axis,
        group_size=group_size,
    )


def _kv_inputs(
    spec_k: QuantizationSpec | None = None,
    spec_v: QuantizationSpec | None = None,
) -> dict[str, dict[str, object]]:
    spec_k = spec_k or _kv_spec()
    spec_v = spec_v or spec_k
    return {
        "cache_k_in": _quantized(spec_k),
        "cache_v_in": _quantized(spec_v),
        "new_k": _tensor([1, 2, 2, 8], "float16"),
        "new_v": _tensor([1, 2, 2, 8], "float16"),
        "position": _tensor([], "int32"),
    }


def test_quantized_kv_append_validator_accepts_int8_and_fp8_granularities() -> None:
    for spec in (
        _kv_spec(),
        _kv_spec(granularity="per_axis", axis=1),
        _kv_spec(granularity="per_axis", axis=2),
        _kv_spec(granularity="per_group", axis=3, group_size=3),
        _kv_spec(scheme="scaled-fp8-e4m3fn/v1"),
        _kv_spec(
            scheme="scaled-fp8-e4m3fn/v1",
            granularity="per_group",
            axis=3,
            group_size=3,
        ),
    ):
        inputs = _kv_inputs(spec)
        assert contract_input_issues("kv-cache/quantized-append/v1", inputs) == []
        outputs = {
            "cache_k_out": _quantized(spec),
            "cache_v_out": _quantized(spec),
        }
        assert (
            contract_boundary_issues("kv-cache/quantized-append/v1", inputs, outputs)
            == []
        )
    asymmetric = _kv_spec(zero_point_value_id=2)
    assert contract_input_issues(
        "kv-cache/quantized-append/v1", _kv_inputs(asymmetric)
    ) == []


def test_quantized_kv_append_validator_rejects_shapes_dtypes_position_and_axes() -> None:
    inputs = _kv_inputs()
    cases = [
        ({"new_k": _tensor([1, 2, 2, 4], "float16")}, "batch, kv_heads, and head_dim must match cache"),
        ({"new_k": _tensor([1, 2, 0, 8], "float16")}, "must have positive"),
        ({"new_k": _tensor([1, 2, 2, 8], "float32")}, "new_k and new_v dtypes must match"),
        ({"new_k": _tensor([1, 2, 2, 8], "float64")}, "new_k dtype must be float16"),
        ({"position": _tensor([2], "int32")}, "position must be a scalar tensor"),
        ({"position": _tensor([], "float32")}, "position must have dtype int32 or int64"),
        ({"cache_v_in": _quantized(_kv_spec((1, 2, 5, 8)))}, "cache_k_in and cache_v_in shapes must match"),
        ({"cache_k_in": _quantized(_kv_spec((1, 2, 0, 8)))}, "must have positive"),
    ]
    for overrides, message in cases:
        issues = contract_input_issues(
            "kv-cache/quantized-append/v1", {**inputs, **overrides}
        )
        assert any(message in issue for issue in issues), (overrides, issues)

    for spec, message in (
        (_kv_spec(granularity="per_axis", axis=0), "per_axis must use axis 1 (per_head) or axis 2 (per_token)"),
        (_kv_spec(granularity="per_group", axis=1, group_size=2), "per_group must use axis 3"),
    ):
        issues = contract_input_issues(
            "kv-cache/quantized-append/v1", _kv_inputs(spec)
        )
        assert any(message in issue for issue in issues), (spec, issues)


def test_quantized_kv_append_relation_requires_identical_shapes_dtypes_and_descriptor() -> None:
    spec = _kv_spec(granularity="per_axis", axis=2)
    inputs = _kv_inputs(spec)
    outputs = {
        "cache_k_out": _quantized(spec),
        "cache_v_out": _quantized(spec),
    }
    assert contract_boundary_issues("kv-cache/quantized-append/v1", inputs, outputs) == []
    # Dynamic parameter value IDs may change while the descriptor stays the same.
    updated = _kv_spec(granularity="per_axis", axis=2)
    updated = QuantizationSpec(
        logical_shape=updated.logical_shape,
        scale_value_id=10,
        scheme=updated.scheme,
        storage_dtype=updated.storage_dtype,
        granularity=updated.granularity,
        axis=updated.axis,
    )
    dynamic_outputs = {
        "cache_k_out": _quantized(updated),
        "cache_v_out": _quantized(updated),
    }
    assert (
        contract_boundary_issues("kv-cache/quantized-append/v1", inputs, dynamic_outputs)
        == []
    )
    static_spec = _kv_spec()
    static_changed = QuantizationSpec(
        logical_shape=static_spec.logical_shape,
        scale_value_id=10,
        scheme=static_spec.scheme,
        storage_dtype=static_spec.storage_dtype,
    )
    static_issues = contract_boundary_issues(
        "kv-cache/quantized-append/v1",
        _kv_inputs(static_spec),
        {
            "cache_k_out": _quantized(static_changed),
            "cache_v_out": _quantized(static_changed),
        },
    )
    assert any("static quantization parameter IDs must match" in issue for issue in static_issues)
    for bad_outputs, message in (
        (
            {
                "cache_k_out": _quantized(_kv_spec((1, 2, 5, 8))),
                "cache_v_out": _quantized(spec),
            },
            "cache_k_out.shape must equal cache_k_in.shape",
        ),
        (
            {
                "cache_k_out": _quantized(_kv_spec(granularity="per_axis", axis=1)),
                "cache_v_out": _quantized(spec),
            },
            "quantization descriptor must match",
        ),
        (
            {
                "cache_k_out": {**_quantized(spec), "dtype": "float16"},
                "cache_v_out": _quantized(spec),
            },
            "cache_k_out.dtype must equal cache_k_in.dtype",
        ),
    ):
        issues = contract_boundary_issues("kv-cache/quantized-append/v1", inputs, bad_outputs)
        assert any(message in issue for issue in issues), (bad_outputs, issues)


def _sdpa_quant_inputs(spec: QuantizationSpec | None = None) -> dict[str, dict[str, object]]:
    spec = spec or _kv_spec()
    return {
        "query": _tensor([1, 8, 3, 8], "float16"),
        "cache_k": _quantized(spec),
        "cache_v": _quantized(spec),
    }


def test_sdpa_quant_kv_validator_accepts_gqa_mask_and_scale_extras() -> None:
    for kv_heads in (8, 2, 1):
        spec = _kv_spec((1, kv_heads, 4, 8))
        inputs = _sdpa_quant_inputs(spec)
        assert contract_input_issues("attention/sdpa-gqa-quant-kv/v1", inputs) == []
        assert (
            contract_boundary_issues(
                "attention/sdpa-gqa-quant-kv/v1",
                inputs,
                {"attn_output": _tensor([1, 8, 3, 8], "float16")},
            )
            == []
        )
    fp8 = _kv_spec(
        scheme="scaled-fp8-e4m3fn/v1",
        granularity="per_group",
        axis=3,
        group_size=3,
    )
    inputs = {
        **_sdpa_quant_inputs(fp8),
        "attention_mask": _tensor([1, 1, 3, 4], "bool"),
        "scale": _tensor([], "float32"),
    }
    assert contract_input_issues("attention/sdpa-gqa-quant-kv/v1", inputs) == []


def test_sdpa_quant_kv_validator_rejects_bad_grouping_mask_scale_and_outputs() -> None:
    inputs = _sdpa_quant_inputs(_kv_spec((1, 3, 4, 8)))
    assert any(
        "query heads must be a multiple of cache kv_heads" in issue
        for issue in contract_input_issues("attention/sdpa-gqa-quant-kv/v1", inputs)
    )
    good = _sdpa_quant_inputs()
    cases = [
        ({"query": _tensor([1, 8, 3, 4], "float16")}, "query and cache head dimensions must match"),
        ({"cache_v": _quantized(_kv_spec((1, 2, 5, 8)))}, "cache_k and cache_v shapes must match"),
        ({"attention_mask": _tensor([1, 1, 3, 5], "bool")}, "attention_mask must be broadcastable"),
        ({"attention_mask": _tensor([1, 1, 3, 4], "float32")}, "attention_mask must have dtype bool"),
        ({"scale": _tensor([2], "float32")}, "scale must be a scalar tensor"),
        ({"scale": _tensor([], "int32")}, "scale dtype must be"),
    ]
    for overrides, message in cases:
        issues = contract_input_issues(
            "attention/sdpa-gqa-quant-kv/v1", {**good, **overrides}
        )
        assert any(message in issue for issue in issues), (overrides, issues)
    for outputs, message in (
        ({"attn_output": _tensor([1, 8, 4, 8], "float16")}, "attn_output.shape must equal query.shape"),
        ({"attn_output": _tensor([1, 8, 3, 8], "float32")}, "attn_output.dtype must equal query.dtype"),
    ):
        issues = contract_boundary_issues("attention/sdpa-gqa-quant-kv/v1", good, outputs)
        assert any(message in issue for issue in issues), (outputs, issues)


def test_quantized_kv_contract_requirements_include_kv_and_derived_tokens() -> None:
    spec = _kv_spec(
        scheme="scaled-fp8-e4m3fn/v1",
        granularity="per_group",
        axis=3,
        group_size=3,
    )
    inputs = _kv_inputs(spec)
    manifest = {
        "inputs": [
            {"name": "cache_k_in", **inputs["cache_k_in"], "stride": []},
            {"name": "cache_v_in", **inputs["cache_v_in"], "stride": []},
            {"name": "new_k", **inputs["new_k"], "stride": []},
            {"name": "new_v", **inputs["new_v"], "stride": []},
            {"name": "position", **inputs["position"], "stride": []},
        ],
        "outputs": [
            {"name": "cache_k_out", **_quantized(spec), "stride": []},
            {"name": "cache_v_out", **_quantized(spec), "stride": []},
        ],
        "quantization_parameters": [
            {"value_id": 1, "dtype": "float32", "shape": [1, 2, 4, 3], "stride": []}
        ],
        "nodes": [],
    }
    requirements = contract_requirements(manifest, "kv-cache/quantized-append/v1")
    assert requirements["features"] == [
        "multiple_outputs",
        "quantization/kv-cache/v1",
        "quantization/scaled-fp8-e4m3fn/v1/per_group",
    ]


def test_lut_q2_contracts_accept_valid_shapes_dtypes_and_declare_feature() -> None:
    for contract_id, dtype in (
        ("linear/lut-q2-w2a16/v1", "float16"),
        ("linear/lut-q2-w2a16-bf16/v1", "bfloat16"),
    ):
        spec = _lut_q2()
        for x_shape, y_shape in (([2, 4], [2, 2]), ([2, 3, 4], [2, 3, 2])):
            inputs = {
                "x": _tensor(x_shape, dtype),
                "weight": _quantized(spec),
            }
            assert contract_input_issues(contract_id, inputs) == []
            assert (
                contract_boundary_issues(contract_id, inputs, {"y": _tensor(y_shape, dtype)})
                == []
            )
        contract = get_contract(contract_id)
        assert contract.inputs == ("x", "weight")
        assert contract.outputs == ("y",)
        assert contract.features == ("quantization/lut-q2/v1",)


@pytest.mark.parametrize(
    ("contract_id", "dtype", "wrong_dtype"),
    [
        ("linear/lut-q2-w2a16/v1", "float16", "float32"),
        ("linear/lut-q2-w2a16-bf16/v1", "bfloat16", "float16"),
    ],
)
def test_lut_q2_contracts_reject_bad_activation_and_weight_metadata(
    contract_id: str, dtype: str, wrong_dtype: str
) -> None:
    spec = _lut_q2()
    good = {"x": _tensor([2, 4], dtype), "weight": _quantized(spec)}
    activation = QuantizationSpec(logical_shape=(2, 4), scale_value_id=9)
    cases = [
        ({"x": _tensor([2, 4], wrong_dtype)}, "x must be ordinary"),
        ({"x": {**_tensor([2, 4], dtype), "quantization": activation.to_dict()}}, "x must be ordinary"),
        ({"x": _tensor([2, 5], dtype)}, "x last dimension must equal weight in_features"),
        ({"weight": _quantized(_nf4())}, "weight must be LUT-Q2"),
        ({"weight": _quantized(_lut_q4())}, "weight must be LUT-Q2"),
        ({"weight": _quantized(_affine_int4())}, "weight must be LUT-Q2"),
        ({"weight": {**_quantized(spec), "dtype": "uint8"}}, "weight must be LUT-Q2"),
        ({"weight": {**_quantized(spec), "shape": [4, 2]}}, "weight shape must equal its quantization logical_shape"),
        ({"weight": {**_quantized(spec), "quantization": []}}, "quantization descriptor must be an object"),
    ]
    for overrides, message in cases:
        issues = contract_input_issues(contract_id, {**good, **overrides})
        assert any(message in issue for issue in issues), (overrides, issues)


@pytest.mark.parametrize(
    ("contract_id", "dtype", "wrong_dtype", "message"),
    [
        ("linear/lut-q2-w2a16/v1", "float16", "float32", "LUT-Q2 y must be ordinary float16"),
        ("linear/lut-q2-w2a16-bf16/v1", "bfloat16", "float16", "LUT-Q2 bf16 y must be ordinary bfloat16"),
    ],
)
def test_lut_q2_contracts_reject_bad_output_dtype_and_shape(
    contract_id: str, dtype: str, wrong_dtype: str, message: str
) -> None:
    spec = _lut_q2()
    inputs = {"x": _tensor([2, 4], dtype), "weight": _quantized(spec)}
    assert any(
        message in issue
        for issue in contract_boundary_issues(
            contract_id, inputs, {"y": _tensor([2, 2], wrong_dtype)}
        )
    )
    assert any(
        "y shape must equal" in issue
        for issue in contract_boundary_issues(
            contract_id, inputs, {"y": _tensor([2, 3], dtype)}
        )
    )
    quantized_y = {**_tensor([2, 2], dtype), "quantization": spec.to_dict()}
    assert any(
        message in issue
        for issue in contract_boundary_issues(contract_id, inputs, {"y": quantized_y})
    )


@pytest.mark.parametrize(
    ("granularity", "group_size", "derived"),
    [
        ("per_block", 4, "quantization/lut-q2/v1/per_block"),
        ("per_group", 3, "quantization/lut-q2/v1/per_group"),
    ],
)
@pytest.mark.parametrize(
    ("contract_id", "dtype"),
    [
        ("linear/lut-q2-w2a16/v1", "float16"),
        ("linear/lut-q2-w2a16-bf16/v1", "bfloat16"),
    ],
)
def test_lut_q2_contract_requirements_include_scheme_and_derived_tokens(
    granularity: str, group_size: int, derived: str, contract_id: str, dtype: str
) -> None:
    spec = _lut_q2(granularity=granularity, group_size=group_size)
    manifest = {
        "inputs": [
            {"name": "x", **_tensor([2, 4], dtype), "stride": []},
            {"name": "weight", **_quantized(spec), "stride": []},
        ],
        "outputs": [{"name": "y", **_tensor([2, 2], dtype), "stride": []}],
        "quantization_parameters": [
            {"value_id": 1, "dtype": "float32", "shape": list(spec.parameter_shape), "stride": []},
            {"value_id": 2, "dtype": "float32", "shape": [4], "stride": []},
        ],
        "nodes": [],
    }
    requirements = contract_requirements(manifest, contract_id)
    assert requirements["features"] == [
        "quantization/lut-q2/v1",
        derived,
    ]
    assert requirements["dtypes"] == ["float16" if dtype == "float16" else "bfloat16", "float32", "uint2"]


@pytest.mark.parametrize(
    ("contract_id", "dtype", "message"),
    [
        ("linear/affine-w4a16/v1", "float16", "weight must be affine INT4/UINT4"),
        ("linear/affine-w4a16-bf16/v1", "bfloat16", "weight must be affine INT4/UINT4"),
        ("linear/nf4-w4a16/v1", "float16", "weight must be NF4"),
        ("linear/nf4-w4a16-bf16/v1", "bfloat16", "weight must be NF4"),
    ],
)
def test_lut_q4_is_not_accepted_by_affine_or_nf4_contracts(
    contract_id: str, dtype: str, message: str
) -> None:
    issues = contract_input_issues(
        contract_id,
        {"x": _tensor([1, 4], dtype), "weight": _quantized(_lut_q4())},
    )
    assert any(message in issue for issue in issues), issues


# -- 0.13 M4 MoE and Gated DeltaNet contracts ------------------------------


def _moe_tensors() -> tuple[dict[str, dict[str, object]], dict[str, dict[str, object]]]:
    inputs = {
        "hidden_states": _tensor([2, 4], "float32"),
        "router_logits": _tensor([2, 5], "float32"),
        "top_k": _tensor([1], "int32"),
        "norm_topk_prob": _tensor([1], "bool"),
        "expert_outputs": _tensor([2, 2, 4], "float32"),
    }
    outputs = {
        "output": _tensor([2, 4], "float32"),
        "topk_indices": _tensor([2, 2], "int32"),
        "topk_weights": _tensor([2, 2], "float32"),
    }
    return inputs, outputs


def test_m4_contract_roles_are_frozen() -> None:
    moe = get_contract("moe/topk-route-combine/v1")
    assert moe.inputs == (
        "hidden_states",
        "router_logits",
        "top_k",
        "norm_topk_prob",
        "expert_outputs",
    )
    assert moe.outputs == ("output", "topk_indices", "topk_weights")
    gdn = get_contract("recurrence/gated-deltanet/v1")
    assert gdn.inputs == ("q", "k", "v", "decay", "beta", "state_in")
    assert gdn.outputs == ("output", "state_out")


def test_moe_contract_accepts_valid_shapes_dtypes_and_derives_features() -> None:
    inputs, outputs = _moe_tensors()
    assert contract_input_issues("moe/topk-route-combine/v1", inputs) == []
    assert (
        contract_boundary_issues("moe/topk-route-combine/v1", inputs, outputs)
        == []
    )
    manifest = {
        "inputs": [{"name": name, **record, "stride": []} for name, record in inputs.items()],
        "outputs": [
            {"name": name, **record, "stride": []} for name, record in outputs.items()
        ],
        "nodes": [],
    }
    requirements = contract_requirements(manifest, "moe/topk-route-combine/v1")
    assert "multiple_outputs" in requirements["features"]


def test_moe_contract_rejects_role_shape_dtype_and_scalar_failures() -> None:
    inputs, outputs = _moe_tensors()
    input_cases = [
        ({"hidden_states": _tensor([2], "float32")}, "hidden_states must be rank 2"),
        ({"hidden_states": _tensor([0, 4], "float32")}, "hidden_states must have positive"),
        ({"hidden_states": _tensor([2, 4], "float64")}, "hidden_states dtype must be float32"),
        (
            {"hidden_states": {**_tensor([2, 4], "float32"), "quantization": {}}},
            "hidden_states must be an ordinary tensor",
        ),
        ({"router_logits": _tensor([3, 5], "float32")}, "router_logits token dimension must equal"),
        ({"router_logits": _tensor([2, 5], "float16")}, "router_logits.dtype must equal"),
        ({"router_logits": _tensor([2, 0], "float32")}, "router_logits must have positive"),
        ({"top_k": _tensor([2], "int32")}, "top_k must be a scalar tensor"),
        ({"top_k": _tensor([1], "int64")}, "top_k must have dtype int32"),
        ({"top_k": {**_tensor([1], "int32"), "value": 0}}, "top_k value must be in [1, E]"),
        ({"top_k": {**_tensor([1], "int32"), "value": 6}}, "top_k value must be in [1, E]"),
        ({"top_k": {**_tensor([1], "int32"), "value": True}}, "top_k value must be an integer"),
        ({"norm_topk_prob": _tensor([2], "bool")}, "norm_topk_prob must be a scalar tensor"),
        ({"norm_topk_prob": _tensor([1], "int32")}, "norm_topk_prob must have dtype bool"),
        (
            {"norm_topk_prob": {**_tensor([1], "bool"), "value": 2}},
            "norm_topk_prob value must be a boolean",
        ),
        ({"expert_outputs": _tensor([2, 4], "float32")}, "expert_outputs must be rank 3"),
        ({"expert_outputs": _tensor([3, 2, 4], "float32")}, "expert_outputs token dimension must equal"),
        ({"expert_outputs": _tensor([2, 2, 3], "float32")}, "expert_outputs hidden dimension must equal"),
        ({"expert_outputs": _tensor([2, 6, 4], "float32")}, "expert_outputs.shape[1] must be in [1, E]"),
        (
            {
                "top_k": {**_tensor([1], "int32"), "value": 3},
                "expert_outputs": _tensor([2, 2, 4], "float32"),
            },
            "expert_outputs.shape[1] must equal top_k",
        ),
        ({"expert_outputs": _tensor([2, 2, 4], "float16")}, "expert_outputs.dtype must equal"),
        ({"expert_outputs": _tensor([2, 0, 4], "float32")}, "expert_outputs must have positive"),
    ]
    for overrides, message in input_cases:
        issues = contract_input_issues(
            "moe/topk-route-combine/v1", {**inputs, **overrides}
        )
        assert any(message in issue for issue in issues), (overrides, issues)

    for role in inputs:
        missing = {key: value for key, value in inputs.items() if key != role}
        assert contract_input_issues("moe/topk-route-combine/v1", missing)

    output_cases = [
        ({"output": _tensor([2, 3], "float32")}, "output.shape must equal hidden_states.shape"),
        ({"output": _tensor([2, 4], "float16")}, "output.dtype must equal hidden_states.dtype"),
        ({"topk_indices": _tensor([2, 2], "float32")}, "topk_indices dtype must be int32 or int64"),
        ({"topk_indices": _tensor([2, 3], "int32")}, "topk_indices.shape must equal [T, K]"),
        ({"topk_weights": _tensor([2, 2], "float16")}, "topk_weights must have dtype float32"),
        ({"topk_weights": _tensor([2, 3], "float32")}, "topk_weights.shape must equal [T, K]"),
        ({"topk_indices": _tensor([2, 2], "int64"), "topk_weights": _tensor([2, 3], "float32")}, "topk_indices and topk_weights shapes must match"),
    ]
    for overrides, message in output_cases:
        issues = contract_boundary_issues(
            "moe/topk-route-combine/v1", inputs, {**outputs, **overrides}
        )
        assert any(message in issue for issue in issues), (overrides, issues)

    assert contract_boundary_issues(
        "moe/topk-route-combine/v1",
        inputs,
        {**outputs, "topk_indices": _tensor([2, 2], "int64")},
    ) == []


def _gdn_tensors() -> tuple[dict[str, dict[str, object]], dict[str, dict[str, object]]]:
    inputs = {
        "q": _tensor([2, 3, 4], "float32"),
        "k": _tensor([2, 3, 4], "float32"),
        "v": _tensor([2, 3, 5], "float32"),
        "decay": _tensor([2, 3], "float32"),
        "beta": _tensor([2, 3], "float32"),
        "state_in": _tensor([2, 3, 4, 5], "float32"),
    }
    outputs = {
        "output": _tensor([2, 3, 5], "float32"),
        "state_out": _tensor([2, 3, 4, 5], "float32"),
    }
    return inputs, outputs


def test_gdn_contract_accepts_valid_shapes_dtypes_and_derives_features() -> None:
    inputs, outputs = _gdn_tensors()
    assert contract_input_issues("recurrence/gated-deltanet/v1", inputs) == []
    assert (
        contract_boundary_issues("recurrence/gated-deltanet/v1", inputs, outputs)
        == []
    )
    manifest = {
        "inputs": [{"name": name, **record, "stride": []} for name, record in inputs.items()],
        "outputs": [
            {"name": name, **record, "stride": []} for name, record in outputs.items()
        ],
        "nodes": [],
    }
    requirements = contract_requirements(
        manifest, "recurrence/gated-deltanet/v1"
    )
    assert "multiple_outputs" in requirements["features"]


def test_gdn_contract_rejects_role_shape_dtype_and_output_failures() -> None:
    inputs, outputs = _gdn_tensors()
    input_cases = [
        ({"q": _tensor([2, 3], "float32")}, "q must be rank 3"),
        ({"q": _tensor([2, 3, 0], "float32")}, "q must have positive"),
        ({"q": _tensor([2, 3, 4], "float64")}, "q dtype must be float32"),
        ({"k": _tensor([2, 3, 5], "float32")}, "k must share q's [B, H, Dk] shape"),
        ({"v": _tensor([2, 4, 5], "float32")}, "v batch and head dimensions must match q"),
        ({"v": _tensor([2, 3, 0], "float32")}, "v must have positive"),
        ({"decay": _tensor([2, 3, 1], "float32")}, "decay must be rank 2"),
        ({"decay": _tensor([2, 4], "float32")}, "decay must have shape [B, H] matching q"),
        ({"beta": _tensor([2, 3], "float16")}, "q, k, v, decay, beta, and state_in dtypes must match"),
        ({"state_in": _tensor([2, 3, 4], "float32")}, "state_in must be rank 4"),
        ({"state_in": _tensor([2, 3, 5, 5], "float32")}, "state_in must share q's [B, H, Dk] dimensions"),
        ({"state_in": _tensor([2, 3, 4, 6], "float32")}, "state_in Dv dimension must equal v Dv"),
        ({"state_in": _tensor([2, 3, 0, 5], "float32")}, "state_in must have positive"),
        (
            {"state_in": {**_tensor([2, 3, 4, 5], "float32"), "quantization": {}}},
            "state_in must be an ordinary tensor",
        ),
    ]
    for overrides, message in input_cases:
        issues = contract_input_issues(
            "recurrence/gated-deltanet/v1", {**inputs, **overrides}
        )
        assert any(message in issue for issue in issues), (overrides, issues)

    for role in inputs:
        missing = {key: value for key, value in inputs.items() if key != role}
        assert contract_input_issues("recurrence/gated-deltanet/v1", missing)

    output_cases = [
        ({"output": _tensor([2, 3, 4], "float32")}, "output.shape must equal [B, H, Dv]"),
        ({"output": _tensor([2, 3, 5], "float16")}, "output.dtype must equal q.dtype"),
        ({"output": _tensor([2, 3], "float32")}, "output must be rank 3"),
        ({"state_out": _tensor([2, 3, 4], "float32")}, "state_out must be rank 4"),
        ({"state_out": _tensor([2, 3, 4, 6], "float32")}, "state_out.shape must equal [B, H, Dk, Dv]"),
        ({"state_out": _tensor([2, 3, 4, 5], "bfloat16")}, "state_out.dtype must equal q.dtype"),
    ]
    for overrides, message in output_cases:
        issues = contract_boundary_issues(
            "recurrence/gated-deltanet/v1", inputs, {**outputs, **overrides}
        )
        assert any(message in issue for issue in issues), (overrides, issues)

    for role in outputs:
        missing = {key: value for key, value in outputs.items() if key != role}
        issues = contract_boundary_issues("recurrence/gated-deltanet/v1", inputs, missing)
        assert any(role in issue for issue in issues)
