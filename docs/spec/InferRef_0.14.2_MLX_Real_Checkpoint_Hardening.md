# InferRef 0.14.2 Patch Brief — MLX Real-Checkpoint & Engine-Parity Hardening

- **Status**: Actionable Patch Checklist (Target Release: `0.14.2`)
- **Baseline**: InferRef `0.14.1`
- **Scope**: 8 targeted improvements from the `0.14.1` full-repo audit and follow-up review to ensure smooth integration with real `mlx-community/*` checkpoints and downstream inference engines (such as Aila). Zero wire/ABI format changes.

---

## Fix 1 [High] — Allow Unselected Standard Dtypes in `read_safetensors`

- **File**: `inferref/quantization/importers/mlx.py` (`_SAFETENSORS_DTYPES`, `_parse_safetensors_header`, `read_safetensors`)
- **Problem**: `_parse_safetensors_header()` currently rejects any tensor in a `.safetensors` file whose dtype is not in `_SAFETENSORS_DTYPES` (`F32`, `F16`, `BF16`, `U32`, `U8`, `I32`) *before* filtering by `names`. Real `mlx-community/*` checkpoints frequently contain unrelated tensors with `I64`, `I8`, `I16`, `U16`, `U64`, `F64`, `F8_E4M3`, `F8_E5M2`, or `BOOL`, causing `import_mlx_affine_linear_testcase(..., safetensors_path=..., layer_prefix=...)` to fail even when the requested layer's `weight`/`scales`/`biases` are valid.
- **Required Change**:
  - Maintain a complete standard safetensors dtype byte-width table for header offset/bounds/overlap validation:
    ```python
    _SAFETENSORS_ITEMSIZE: dict[str, int] = {
        "BOOL": 1, "U8": 1, "I8": 1, "F8_E5M2": 1, "F8_E4M3": 1,
        "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
        "I32": 4, "U32": 4, "F32": 4,
        "I64": 8, "U64": 8, "F64": 8,
    }
    ```
  - Validate `data_offsets` bounds, exact byte length (`math.prod(shape) * itemsize`), and non-overlap across **all** tensors in the file using `_SAFETENSORS_ITEMSIZE`.
  - Enforce `entry.dtype_name in _SAFETENSORS_DTYPES` **only** for tensors actually selected by `names` (or all tensors when `names is None`).
  - Return owned writable copies (`np.frombuffer(...).reshape(entry.shape).copy()`) from `read_safetensors` so callers do not hit read-only buffer errors.
- **Test**: Add unit tests in `tests/test_importer_mlx.py` with a `.safetensors` file containing an extra `I64` and `BOOL` tensor alongside valid `layer.0.{weight,scales,biases}`, verifying:
  - `read_safetensors(path, names=["layer.0.weight", "layer.0.scales", "layer.0.biases"])` and `import_mlx_affine_linear_testcase(...)` succeed.
  - Selecting the unsupported `I64` tensor directly still fails closed with `QuantizationError`.
  - Overlapping or out-of-bounds `data_offsets` on an unselected tensor still fail closed.

---

## Fix 2 [Medium] — Preserve Native `float16` / `bfloat16` `scales` & `biases` in `import_mlx_affine_weight`

- **File**: `inferref/quantization/importers/mlx.py` (`_parameter_to_float32`, `import_mlx_affine_weight`, `import_mlx_affine_linear_testcase`)
- **Problem**: `frontend/mlx/hierarchical.py` preserves `float16`, `bfloat16` (`uint16` carrier), and `float32` parameter dtypes in `TracePackage`, whereas `import_mlx_affine_weight()` unconditionally upcasts `scales` and `biases` to `float32`. Downstream engines testing against offline-imported `v0.4 TestCase` artifacts never exercise their `fp16`/`bf16` scale/bias loading paths.
- **Required Change**:
  - Preserve the original wire dtype (`float32`, `float16`, or `bfloat16` via `uint16` carrier) of `scales` and `biases` in `ImportedQuantization` / `v0.4 TestCase` (still decode to `float32` temporarily to validate `np.all(np.isfinite(...))` and fail closed on NaN/Inf).
  - Verify `dequantize_mlx_affine()` and `mlx_affine_linear_w{4,8}a16{,_bf16}()` already accept `float16`/`bfloat16`/`float32` `TensorView` parameters (they do via `_mlx_parameter`) and produce bit-identical `float32` results.
- **Test**: Add regression tests in `tests/test_importer_mlx.py` verifying that importing `float16` and `bfloat16` `scales`/`biases` preserves their exact wire dtypes in the saved `v0.4 TestCase` while matching `float32`-cast reference outputs bit-for-bit.

---

## Fix 3 [Medium] — Remove Unnecessary `_require_mlx_lm()` Gate in `trace_mlx_lm_step`

- **File**: `inferref/frontend/mlx/mlx_lm.py` (`trace_mlx_lm_step`, `_normalise_prompt_tokens`)
- **Problem**: `trace_mlx_lm_step(model, prompt_tokens, ...)` unconditionally calls `_require_mlx_lm()` at entry even though the function body never imports or uses any symbol from `mlx_lm` (it only wraps the caller-supplied `model` with `_MlxLmStepAdapter` to forward `cache` and extract logits). This unnecessarily blocks Windows users running compatible MLX models on `mlx-cpu`. In addition, passing a 1D Python `list[int]` for `prompt_tokens` converts silently to 1D `mx.array`, whereas real `mlx-lm` models expect 2D `[batch, seq_len]`.
- **Required Change**:
  - Do not require `import mlx_lm` inside `trace_mlx_lm_step()` when a `model` object is already passed in. Keep `_require_mlx_lm()` only if/where an actual `mlx_lm` API (such as `mlx_lm.load`) is invoked.
  - In `_normalise_prompt_tokens()`, if a 1D Python `list`/`tuple` of integers is passed (e.g., `[1, 2, 3]`), either wrap it as 2D `[[1, 2, 3]]` or explicitly reject 1D token sequences with a clear `HierarchicalTraceError` explaining that `[batch, seq_len]` 2D tokens are required (prefer fail-closed or documented 2D requirement matching `mlx-lm` convention).
- **Test**: Update `tests/test_frontend_mlx_unit.py` to verify `trace_mlx_lm_step()` works end-to-end with a compatible fake-MLX model even when `mlx_lm` is absent (including on Windows), and test `prompt_tokens` shape validation.

---

## Fix 4 [Medium] — Support Tied Embeddings (`embed_tokens.as_linear`) in MLX Hierarchical Tracer

- **File**: `inferref/frontend/mlx/hierarchical.py` (`_ModuleDispatcher`, `_StepCapture`, `_leaf_kind`)
- **Problem**: Many `mlx-lm` / `mlx-community` models (Qwen, Gemma, Llama) use tied embeddings and call `embed_tokens.as_linear(hidden)` instead of `lm_head(hidden)`. Because `_ModuleDispatcher` only patches `__call__`, the final LM-head projection is invisible in the trace and cannot be isolated by 2D alignment.
- **Required Change**:
  - For selected `Embedding` / `QuantizedEmbedding` modules whose class defines a callable `as_linear`, also temporarily patch `as_linear` in `_ModuleDispatcher.attach()` (with the same `type(module) is cls` guard and guaranteed restoration in `detach()`).
  - When `as_linear` executes, record a leaf operator with `op=LMHEAD` (or `QUANTIZED_LINEAR` when quantized) and a corresponding span (e.g., path `<embed_path>.as_linear` or `lm_head` alias), reusing the module's attached quantization descriptor when `QuantizedEmbedding` is MLX-affine quantized.
- **Test**: Add a unit test in `tests/test_frontend_mlx_unit.py` for a fake-MLX model with tied `QuantizedEmbedding` calling `embed_tokens.as_linear(h)`, asserting that both the embedding lookup and the final `as_linear` projection appear as distinct captured leaf operators with attached `QuantizationSpec` and valid `TracePackage` validation.

---

## Fix 5 [Low] — Add Consistent `linear_mlx_affine_*_reference` Aliases

- **File**: `inferref/quantization/reference.py`, `inferref/quantization/__init__.py`
- **Problem**: Existing reference helpers follow `linear_<scheme>_reference` naming (`linear_nf4_reference`, `linear_int4_reference`, `linear_scaled_fp8_reference`), whereas the MLX helpers are named `mlx_affine_linear_w{4,8}a16{,_bf16}`.
- **Required Change**:
  - Keep `mlx_affine_linear_w4a16`, `mlx_affine_linear_w4a16_bf16`, `mlx_affine_linear_w8a16`, `mlx_affine_linear_w8a16_bf16` unchanged for backward compatibility.
  - Add matching aliases (`linear_mlx_affine_w4a16_reference`, `linear_mlx_affine_w4a16_bf16_reference`, `linear_mlx_affine_w8a16_reference`, `linear_mlx_affine_w8a16_bf16_reference`) and lazy-export them in `inferref/quantization/__init__.py`.
- **Test**: Assert the aliases resolve to the exact same callables in `tests/test_quantization_mlx_affine.py`.

---

## Fix 6 [High] — Fail Closed on Multi-Input / Non-2D Quantized Leaves (e.g., MoE `QuantizedSwitchLinear`)

- **File**: `inferref/frontend/mlx/hierarchical.py` (`_leaf_kind`, `_emit_leaf_op`, `_prepare_quantized_leaf`)
- **Problem**: `_looks_quantized()` matches any module exposing `(bits, group_size, mode, weight, scales, biases)`—including MLX MoE modules such as `QuantizedSwitchLinear` that take multiple tensor inputs `(x, indices)` and store 3D `[num_experts, out, in_packed]` weights. However, `_emit_leaf_op()` currently constructs `positional = (TensorRef(frame.input_ids[0]), TensorRef(frame.quant.weight_id))`, silently dropping `frame.input_ids[1:]` (the expert indices). This violates InferRef's fail-closed invariant and would corrupt MoE traces (e.g., Qwen4-35B-A3B).
- **Required Change**:
  - In `_emit_leaf_op()`, if `frame.quant is not None` and `len(frame.input_ids) != 1`, refuse to silently drop extra inputs and raise `HierarchicalTraceError` stating that multi-input quantized modules (such as MoE `QuantizedSwitchLinear` / `QuantizedGatherMM`) are not yet supported as `QuantizedLinear` leaves.
  - In `_prepare_quantized_leaf()`, reject non-2D quantized weights (e.g., 3D MoE expert stacks) with a clear `HierarchicalTraceError` when `selection.leaf_kind == QUANTIZED_LINEAR` (dedicated MoE quantized ops `QuantizedSwitchLinear` / `QuantizedGatherMM` can be added in `0.15`).
- **Test**: Add a regression test in `tests/test_frontend_mlx_unit.py` with a duck-typed multi-input quantized module (`forward(x, indices)` with 2D or 3D packed weights), verifying `compile_mlx_step_trace()` fails closed with `HierarchicalTraceError` instead of silently dropping `indices`.

---

## Fix 7 [Medium] — Eliminate 8x Temporary `uint32` Memory Spike in `unpack_mlx_uint32_weight`

- **File**: `inferref/quantization/importers/mlx.py` (`unpack_mlx_uint32_weight`)
- **Problem**: `codes = ((packed_u32[..., None] >> shifts) & mask).astype(np.uint8)` materializes two full `uint32` broadcast intermediates (`8x` the packed input size each for 4-bit). For a 1B-parameter fused MoE 4-bit tensor (`0.5 GB` packed), this causes an `~8–9 GB` transient RAM spike before producing the `1 GB` `uint8` output.
- **Required Change**:
  - Pre-allocate the output `uint8` array `out = np.empty((*packed_u32.shape, pack_factor), dtype=np.uint8)` and unpack in bounded chunks over flattened leading rows (e.g., chunking when `packed_u32.nbytes > 16 MiB`) so temporary allocation stays bounded while remaining pure `numpy`, vectorized, and bit-identical to the current implementation.
- **Test**: Add a unit test in `tests/test_importer_mlx.py` verifying chunked/low-peak `unpack_mlx_uint32_weight` matches the naive reference formula bit-for-bit across 1D/2D/3D shapes, non-chunk-multiple row counts, and both `bits=4` and `bits=8` (plus `group_size in {32, 64, 128}`).

---

## Fix 8 [Docs / Guidance] — Document FP32 Mathematical Reference vs. MLX Native Reference Semantics

- **Files**: `docs/spec/InferRef_0.14_MLX_Affine_Contract.md`, `docs/index.md`
- **Problem**: InferRef 0.14 provides two distinct reference modes for MLX affine layers—(1) **FP32 Mathematical Reference** from `importers/mlx.py` / `reference.py` (`float32` dequant + `float32` matmul + single round), and (2) **MLX Native Execution Reference** captured live from `mlx.nn.QuantizedLinear` via `frontend/mlx/hierarchical.py`. Without documenting this distinction, downstream fused kernels (e.g., Aurex ESIMD/DPAS with BF16 scales/biases and different accumulation/rounding order) can be misclassified by automated repair loops if compared with overly tight tolerances against the wrong reference mode.
- **Required Change**:
  - Keep the existing `float32` mathematical contract unchanged in `reference.py` and `cpp/include/inferref/quantization.hpp`.
  - Add a short, explicit guidance section explaining when to use **FP32 Mathematical Reference** (offline importer / unit kernel math correctness) vs. **MLX Native Reference** (live frontend trace / framework behavior parity), and recommended tolerance calibration (`atol`/`rtol`) for fused FP16/BF16 dequant + FP32 DPAS accumulation kernels.

---

## Release Checklist (`0.14.2`)

1. Bump version to `0.14.2` in `pyproject.toml` and `inferref/ir/version.py`.
2. Add a concise `## 0.14.2` entry in `CHANGELOG.md` and `docs/index.md` (if release notes are added).
3. Run `ruff check` and full `pytest` suite (including `@pytest.mark.mlx` on Windows `mlx-cpu`).