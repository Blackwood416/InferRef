# InferRef 0.14.1 Patch Brief — MLX Frontend & Packaging Hardening

- **Status**: Actionable Patch Checklist (Target Release: `0.14.1`)
- **Baseline**: InferRef `0.14.0`
- **Scope**: 4 targeted fixes from the `0.14.0` code review. Zero wire/ABI format changes; zero breaking changes to M1/M2/M4.

---

## Fix 1 [Medium] — Align `mlx-lm` Optional Dependency Platform Markers

- **File**: `pyproject.toml` (lines 50–54)
- **Problem**: `mlx-lm` currently lists `"mlx-lm>=0.30; sys_platform == 'win32'"`, which (a) does not pull `mlx-cpu` on Windows if installed without `inferref[mlx]`, and (b) contradicts `inferref/frontend/mlx/mlx_lm.py`, which explicitly states that `mlx-lm` cannot be imported on Windows because it imports the POSIX-only `resource` module.
- **Required Change**:
  - Remove the `win32` entry from `mlx-lm` in `pyproject.toml` (keep `darwin` and `linux` only) so `pyproject.toml` matches `mlx_lm.py`'s platform contract:
    ```toml
    mlx-lm = [
        "mlx-lm>=0.30; sys_platform == 'darwin'",
        "mlx-lm[cpu]>=0.30; sys_platform == 'linux'",
    ]
    ```
  - Update any install note in `README.md` / `docs/` if it implies `pip install "inferref[mlx-lm]"` is supported on native Windows.
- **Test**: Assert in packaging/metadata tests that `mlx-lm` optional dependencies only target `darwin` and `linux`, while `mlx` targets `darwin`, `linux`, and `win32` (with `mlx-cpu` on `win32`).

---

## Fix 2 [Medium] — Make `granularity` Effective (or Fail-Closed) in `compile_mlx_step_trace`

- **File**: `inferref/frontend/mlx/hierarchical.py` (lines 160, 177–186, `_select_modules` / `_build_regions`)
- **Problem**: `compile_mlx_step_trace(..., granularity="region")` accepts `"region"` or `"module"` and validates the string, but `granularity` is never passed to `_select_modules` or `_build_regions`, making `"module"` a silent no-op identical to `"region"`.
- **Required Change**:
  - Pass `granularity` into `_select_modules` / `_build_regions` and implement distinct, well-defined behavior:
    - `granularity="region"` (default): retain current behavior (capture `WholeModel`, `TransformerBlock`, `Attention`, `MLP`, and leaf modules).
    - `granularity="module"`: capture `WholeModel` plus flat leaf modules only (skip intermediate container spans `TransformerBlock` / `Attention` / `MLP` so callers get a flat module-level trace).
  - *(Alternative if flat mode is not desired: restrict `granularity` to `"region"` only and raise `HierarchicalTraceError` for `"module"`—do not leave a validated-but-unused parameter.)*
- **Test**: Add a unit test in `tests/test_frontend_mlx_unit.py` verifying that `granularity="region"` and `granularity="module"` produce the expected distinct region sets on a multi-layer fake-MLX transformer model (or, if narrowed, that `"module"` fails closed).

---

## Fix 3 [Medium/Low] — Prevent `super().__call__` Re-Entrant Double Capture in `_ModuleDispatcher`

- **File**: `inferref/frontend/mlx/hierarchical.py` (lines 494–540, `_ModuleDispatcher`)
- **Problem**: `_ModuleDispatcher.attach()` patches `__call__` on every selected class and dispatches purely on `by_id.get(id(module))`. If both a base class and a subclass are present in `selections` (e.g., `CustomLinear(QuantizedLinear)`) and the subclass's `__call__` invokes `super().__call__(...)`, the patched base class `__call__` matches the same `id(module)` and records duplicate operators/spans for a single forward call.
- **Required Change**:
  - Pass `cls` into `_make_dispatcher(cls, original)` and guard dispatch with `type(module) is cls` (or track active module IDs in `_StepCapture` via an `active_ids: set[int]` guard):
    ```python
    def _make_dispatcher(self, cls: type, original: Any) -> Any:
        capture = self._capture
        by_id = self._by_id

        def __call__(module: Any, *args: Any, **kwargs: Any) -> Any:
            if type(module) is not cls:
                return original(module, *args, **kwargs)
            selection = by_id.get(id(module))
            if selection is None:
                return original(module, *args, **kwargs)
            return capture.invoke(selection, module, original, args, kwargs)

        return __call__
    ```
- **Test**: Add a regression test in `tests/test_frontend_mlx_unit.py` with a subclass `SubLinear(BaseLinear)` whose `__call__` calls `super().__call__(x)` alongside a `BaseLinear` sibling in the same model, asserting each module produces exactly 1 operator and 1 span.

---

## Fix 4 [Low] — Explicitly Evaluate `view(uint16)` Output in `_bfloat16_uint16`

- **File**: `inferref/frontend/mlx/convert.py` (lines 124–156, `_bfloat16_uint16`)
- **Problem**: `to_numpy()` calls `_eval_array(array, adapter)` on the input, but `_bfloat16_uint16()` then creates a new lazy view (`raw = view(view_dtype)`) and passes it directly to `_numpy_from_array(raw, ...)` without calling `_eval_array(raw, adapter)`.
- **Required Change**:
  - Call `_eval_array(raw, adapter)` immediately before `return _numpy_from_array(raw, np.dtype("uint16"), "bfloat16 raw carrier")`.
- **Test**: Add a fake-MLX unit test in `tests/test_frontend_mlx_unit.py` where `view("uint16")` returns a lazy array that asserts `mx.eval()` was called on the viewed array before `__array__()` is read.

---

## Release Checklist (`0.14.1`)

1. Bump version to `0.14.1` in `pyproject.toml` and `inferref/ir/version.py`.
2. Add a concise `## 0.14.1` section to `CHANGELOG.md`.
3. Run `ruff check` and full `pytest` suite (including `@pytest.mark.mlx` on Windows `mlx-cpu`).