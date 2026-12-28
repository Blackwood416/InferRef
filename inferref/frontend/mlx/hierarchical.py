"""Module/region-level step tracer for the optional MLX frontend (freeze §9.3).

MLX has no dispatch-mode equivalent that is stable enough to intercept every
``mlx.core`` primitive, so the MLX frontend captures at *module boundaries*:
one synthetic operator per leaf module invocation, plus nested region spans
for the selected container modules (``WholeModel``, ``TransformerBlock``,
``Attention``, ``MLP`` and leaf modules such as ``QuantizedLinear``).

Python special-method lookup reads ``__call__`` from the *class*, never from the
instance, so calls are intercepted by temporarily replacing ``__call__`` on each
distinct selected module class with a dispatcher keyed by module identity.
Every patched class is restored in ``finally``. ``mx.eval`` is called at each
captured boundary (inputs on enter, outputs on exit) so lazy MLX graphs do not
accumulate.

Automatic leaf quantization recognises ``mlx.nn.QuantizedLinear`` and
``QuantizedSwitchLinear`` (or a duck-typed module with
``bits``/``group_size``/``mode`` plus ``weight``/``scales``) and attaches the
MLX affine or microscaling (``mxfp4``/``mxfp8``/``nvfp4``)
``QuantizationSpec`` descriptor with unpacked logical codes and raw-preserved
scale/bias tensors. Microscaling leaves carry raw ``uint8`` scale bytes and,
for ``nvfp4`` only, an optional scalar float32 ``global_scale``.
``QuantizedSwitchLinear`` preserves every dynamic input (``x``, expert
``indices``, ...) with the 3D ``[E, O, I]`` weight last; unrecognized
multi-input quantized modules and unsupported configurations fail closed.
"""

from __future__ import annotations

import importlib.metadata
import platform
import re
import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from inferref import doctor as _doctor
from inferref.frontend.mlx import convert
from inferref.ir.graph import Graph, GraphIO
from inferref.ir.manifest import (
    Capture,
    Determinism,
    Environment,
    Execution,
    Manifest,
    ModelInfo,
    NamedVersion,
    SourcePolicy,
)
from inferref.ir.module import ModuleRecord
from inferref.ir.operator import Annotation, OperatorRecord
from inferref.ir.package import TracePackage
from inferref.ir.region import RegionRecord
from inferref.ir.tensor_value import CaptureInfo, Device, TensorValueRecord
from inferref.ir.validate import validate_package
from inferref.ir.values import TensorRef
from inferref.ir.version import (
    FORMAT,
    FORMAT_VERSION,
    INFERREF_VERSION,
    QUANTIZED_FORMAT_VERSION,
)
from inferref.quantization.importers.mlx import unpack_mlx_uint32_weight
from inferref.quantization.spec import (
    MLX_AFFINE_SCHEMES,
    MLX_MICROSCALING_GROUP_SIZE,
    MLX_MICROSCALING_SCALE_DTYPES,
    MLX_MICROSCALING_SCHEMES,
    QuantizationSpec,
)
from inferref.region.boundary import derive_boundary
from inferref.tensor import codec

FRONTEND_VERSION = "0.1"

#: Default selector for decoder blocks: a module path ending in
#: ``layers.<digits>``, optionally below a prefix such as ``model.``.
DECODER_LAYER_PATTERN = r"(?:^|\.)layers\.\d+$"

#: Leaf projection names that are always captured as ``Linear`` leaves.
PROJECTION_NAMES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
)

ATTENTION_NAMES = ("self_attn", "linear_attn", "attention")
NORM_LEAF_NAMES = ("input_layernorm", "post_attention_layernorm")

WHOLE_MODEL = "WholeModel"
TRANSFORMER_BLOCK = "TransformerBlock"
ATTENTION = "Attention"
MLP = "MLP"
LINEAR = "Linear"
EMBEDDING = "Embedding"
LMHEAD = "LMHead"
QUANTIZED_LINEAR = "QuantizedLinear"
QUANTIZED_SWITCH_LINEAR = "QuantizedSwitchLinear"
NORM = "Norm"

_STEP_ID = re.compile(r"[A-Za-z0-9_.-]+")
_MLX_BITS = (2, 3, 4, 5, 6, 8)
_MLX_GROUP_SIZES = (32, 64, 128)
_MLX_MICROSCALING_MODE_SCHEMES = {
    "mxfp4": "mlx-mxfp4/v1",
    "mxfp8": "mlx-mxfp8/v1",
    "nvfp4": "mlx-nvfp4/v1",
}
_MLX_MICROSCALING_MODE_BITS = {"mxfp4": 4, "mxfp8": 8, "nvfp4": 4}
_PARAMETER_DTYPES = ("float32", "float16", "bfloat16")


class HierarchicalTraceError(ValueError):
    """Raised when an MLX step trace cannot be compiled as requested."""


@dataclass(frozen=True)
class _Selection:
    """One module that receives a span (and optionally a synthetic operator)."""

    path: str
    kind: str
    module: Any
    module_id: int
    module_stack: tuple[int, ...]
    leaf_kind: str | None = None
    quant_path: str | None = None


@dataclass(frozen=True)
class _Span:
    """An observed module execution over synthetic operator indices."""

    path: str
    kind: str
    first_index: int
    last_index: int


@dataclass
class _QuantizedLeaf:
    """Resolved MLX affine or microscaling quantization for one leaf module."""

    weight_id: int
    bias_id: int | None
    spec: QuantizationSpec


@dataclass
class _Frame:
    sel: _Selection
    start_index: int
    input_ids: list[int] = field(default_factory=list)
    quant: _QuantizedLeaf | None = None


# -- public API ------------------------------------------------------------


def compile_mlx_step_trace(
    model: Any,
    inputs: Any,
    *,
    output_dir: str | Path,
    step_id: str = "step",
    output_name: str = "output",
    granularity: str = "region",
    include_leaf_quantization: bool = True,
    layer_pattern: str = DECODER_LAYER_PATTERN,
    model_name: str = "unknown",
    seed: int | None = None,
    mx: Any | None = None,
) -> TracePackage:
    """Run one MLX step and compile a module/region hierarchical trace.

    ``inputs`` may be a single MLX array, a mapping of keyword arguments, or a
    sequence of positional arguments. ``mx`` optionally injects a fake/duck
    typed adapter for tests without real MLX installed.

    ``granularity="region"`` captures ``WholeModel`` plus nested
    ``TransformerBlock``/``Attention``/``MLP`` container spans and leaf
    modules. ``granularity="module"`` captures ``WholeModel`` plus flat leaf
    modules only, skipping intermediate container spans.
    """
    if not _STEP_ID.fullmatch(step_id):
        raise HierarchicalTraceError(
            f"step_id {step_id!r} must match {_STEP_ID.pattern!r}"
        )
    if granularity not in ("region", "module"):
        raise HierarchicalTraceError(
            f"unsupported granularity {granularity!r}; expected 'region' or 'module'"
        )
    adapter = convert.resolve_mx(mx)
    named = _named_modules(model)
    module_records, id_by_path = _module_records(named)
    selections = _select_modules(
        named,
        id_by_path,
        layer_pattern,
        include_leaf_quantization,
        granularity=granularity,
    )

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    execution_device = _execution_device(adapter)
    table = _ValueTable(root, adapter, _device_from_string(execution_device))

    capture = _StepCapture(
        adapter=adapter,
        table=table,
        include_leaf_quantization=include_leaf_quantization,
    )
    dispatcher = _ModuleDispatcher(capture, selections)
    graph_inputs, invoke = _prepare_inputs(inputs, table)

    dispatcher.attach()
    try:
        result = invoke(model)
    finally:
        dispatcher.detach()

    if not _is_array(result):
        raise HierarchicalTraceError(
            f"step output must be a tensor, got {type(result).__name__}; wrap the "
            "model in a module that returns the step tensor to trace"
        )
    if not capture.operators:
        raise HierarchicalTraceError(
            "step trace recorded no leaf module operators; ensure the model has "
            "recognized leaf modules such as Linear/QuantizedLinear/"
            "QuantizedSwitchLinear/Embedding/*Norm"
        )
    output_id = table.intern_array(result, role="output")
    graph_outputs = [GraphIO(name=output_name, value=TensorRef(output_id))]

    graph = Graph(
        operators=list(capture.operators),
        values=list(table.values),
        inputs=graph_inputs,
        outputs=graph_outputs,
    )
    graph.recompute_links()
    regions = _build_regions(graph, capture.spans, step_id)

    has_quantization = any(
        value.quantization is not None for value in graph.values
    )
    manifest = _build_manifest(
        adapter=adapter,
        execution_device=execution_device,
        model_name=model_name,
        seed=seed,
        has_quantization=has_quantization,
    )
    package = TracePackage(
        manifest=manifest,
        graph=graph,
        modules=module_records,
        sources=[],
        regions=regions,
        storages=[],
        root=root,
    )
    package.save(root)
    errors = [
        issue
        for issue in validate_package(package, check_payloads=True)
        if issue.severity == "error"
    ]
    if errors:
        raise HierarchicalTraceError(
            "compiled MLX step trace is invalid: "
            + "; ".join(str(issue) for issue in errors)
        )
    return package


# -- array helpers ---------------------------------------------------------


def _is_array(value: Any) -> bool:
    return (
        hasattr(value, "dtype")
        and hasattr(value, "shape")
        and (
            isinstance(value, np.ndarray)
            or callable(getattr(value, "__array__", None))
            or callable(getattr(value, "view", None))
        )
    )


def _iter_arrays(value: Any) -> Iterator[Any]:
    if _is_array(value):
        yield value
        return
    if isinstance(value, Mapping):
        for item in value.values():
            yield from _iter_arrays(item)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_arrays(item)


def _call_eval(adapter: Any | None, arrays: list[Any]) -> None:
    if adapter is None or not arrays:
        return
    eval_fn = getattr(adapter, "eval", None)
    if callable(eval_fn):
        mlx_arrays = [item for item in arrays if not isinstance(item, np.ndarray)]
        if mlx_arrays:
            eval_fn(*mlx_arrays)


# -- module discovery / selection -----------------------------------------


def _named_modules(model: Any) -> dict[str, Any]:
    named_fn = getattr(model, "named_modules", None)
    if not callable(named_fn):
        raise HierarchicalTraceError(
            f"model must provide named_modules(), got {type(model).__name__}"
        )
    try:
        pairs = list(named_fn())
    except Exception as exc:
        raise HierarchicalTraceError(
            f"model.named_modules() failed: {type(exc).__name__}: {exc}"
        ) from exc
    if not pairs:
        raise HierarchicalTraceError("model.named_modules() returned no modules")
    named: dict[str, Any] = {}
    for entry in pairs:
        try:
            path, module = entry
        except (TypeError, ValueError) as exc:
            raise HierarchicalTraceError(
                "model.named_modules() must yield (path, module) pairs"
            ) from exc
        if not isinstance(path, str):
            raise HierarchicalTraceError(
                f"module path must be a string, got {type(path).__name__}"
            )
        named[path] = module
    if "" not in named:
        named = {"": model, **named}
    return named


def _module_type_name(module: Any) -> str:
    cls = type(module)
    return f"{cls.__module__}.{cls.__qualname__}"


def _module_records(
    named: Mapping[str, Any],
) -> tuple[list[ModuleRecord], dict[str, int]]:
    paths = [""] + [path for path in named if path != ""]
    id_by_path = {path: index for index, path in enumerate(paths)}
    records: list[ModuleRecord] = []
    for path in paths:
        if path == "":
            parent_id = None
        else:
            parent_path = path.rsplit(".", 1)[0] if "." in path else ""
            parent_id = id_by_path.get(parent_path)
        records.append(
            ModuleRecord(
                id=id_by_path[path],
                path=path,
                type=_module_type_name(named[path]),
                parent_id=parent_id,
            )
        )
    return records, id_by_path


def _module_stack(path: str, id_by_path: Mapping[str, int]) -> tuple[int, ...]:
    if path == "":
        return (id_by_path[""],)
    parts = path.split(".")
    stack: list[int] = [id_by_path[""]]
    for index in range(1, len(parts) + 1):
        prefix = ".".join(parts[:index])
        module_id = id_by_path.get(prefix)
        if module_id is not None and module_id not in stack:
            stack.append(module_id)
    return tuple(stack)


def _safe_getattr(module: Any, name: str) -> Any:
    try:
        return getattr(module, name)
    except Exception:
        return None


def _looks_quantized(module: Any) -> bool:
    """Detect MLX affine or microscaling quantized modules.

    Explicit MLX quantized class names are always recognised. Duck-typed
    modules require ``bits``/``group_size``/``mode`` plus ``weight``/``scales``;
    ``biases`` is deliberately not required so microscaling modules without
    biases are captured while affine modules missing biases still fail closed
    during quantized leaf preparation.
    """
    class_name = type(module).__name__
    if class_name in (
        QUANTIZED_LINEAR,
        "QuantizedEmbedding",
        QUANTIZED_SWITCH_LINEAR,
    ):
        return True
    return all(
        _safe_getattr(module, name) is not None
        for name in ("bits", "group_size", "mode", "weight", "scales")
    )


def _leaf_kind(path: str, module: Any, include_leaf_quantization: bool) -> str | None:
    class_name = type(module).__name__
    leaf_name = path.rsplit(".", 1)[-1] if path else ""
    if class_name == QUANTIZED_LINEAR:
        return QUANTIZED_LINEAR
    if class_name == QUANTIZED_SWITCH_LINEAR:
        return QUANTIZED_SWITCH_LINEAR
    if class_name == "QuantizedEmbedding":
        return EMBEDDING
    if include_leaf_quantization and _looks_quantized(module):
        return QUANTIZED_LINEAR
    if path and leaf_name == "lm_head":
        return LMHEAD
    if class_name == "Linear":
        return LINEAR
    if class_name == "Embedding":
        return EMBEDDING
    if class_name.endswith("Norm"):
        return class_name
    if path and leaf_name in PROJECTION_NAMES:
        return LINEAR
    if path and (leaf_name in NORM_LEAF_NAMES or leaf_name.endswith("_norm")):
        return class_name if class_name.endswith("Norm") else NORM
    return None


def _container_kind(path: str, layer_re: re.Pattern[str]) -> str | None:
    if layer_re.search(path):
        return TRANSFORMER_BLOCK
    leaf_name = path.rsplit(".", 1)[-1]
    if leaf_name in ATTENTION_NAMES:
        return ATTENTION
    if leaf_name == "mlp":
        return MLP
    return None


def _select_modules(
    named: Mapping[str, Any],
    id_by_path: Mapping[str, int],
    layer_pattern: str,
    include_leaf_quantization: bool,
    *,
    granularity: str = "region",
) -> list[_Selection]:
    try:
        layer_re = re.compile(layer_pattern)
    except re.error as exc:
        raise HierarchicalTraceError(
            f"invalid layer_pattern {layer_pattern!r}: {exc}"
        ) from exc
    paths = [""] + [path for path in named if path != ""]
    layer_paths = [path for path in paths if path != "" and layer_re.search(path)]
    if not layer_paths:
        default_re = re.compile(DECODER_LAYER_PATTERN)
        has_layers = any(
            path != "" and default_re.search(path) for path in paths
        )
        if has_layers:
            raise HierarchicalTraceError(
                f"no decoder layer modules match {layer_pattern!r}; pass "
                "layer_pattern for a model that does not use 'layers.<i>'"
            )

    selections: list[_Selection] = []
    seen_modules: set[int] = set()
    for path in paths:
        module = named[path]
        module_key = id(module)
        if module_key in seen_modules:
            continue
        leaf_kind = _leaf_kind(path, module, include_leaf_quantization)
        if path == "":
            kind = WHOLE_MODEL
        else:
            container_kind = _container_kind(path, layer_re)
            if granularity == "module" and leaf_kind is None:
                continue
            if leaf_kind is not None:
                kind = leaf_kind
            elif container_kind is not None:
                kind = container_kind
            else:
                continue
        if path != "" and leaf_kind is None and kind is None:
            continue
        seen_modules.add(module_key)
        selections.append(
            _Selection(
                path=path,
                kind=kind or WHOLE_MODEL,
                module=module,
                module_id=id_by_path[path],
                module_stack=_module_stack(path, id_by_path),
                leaf_kind=leaf_kind,
            )
        )

    if not layer_paths and len(selections) == 1 and selections[0].leaf_kind is None:
        raise HierarchicalTraceError(
            "model has no selected modules to trace; expected at least one "
            "Linear/QuantizedLinear/QuantizedSwitchLinear/Embedding/*Norm/"
            "lm_head/projection leaf or a layers.<i> block"
        )
    return selections


# -- call interception -----------------------------------------------------


class _ModuleDispatcher:
    """Temporarily patches each selected module class's ``__call__``/``as_linear``."""

    def __init__(self, capture: _StepCapture, selections: list[_Selection]) -> None:
        self._capture = capture
        self._by_id = {id(selection.module): selection for selection in selections}
        self._as_linear_selections: dict[int, _Selection] = {}
        self._patched: list[tuple[Any, bool, Any]] = []
        self._patched_as_linear: list[tuple[Any, bool, Any]] = []

    def attach(self) -> None:
        classes: dict[type, tuple[bool, Any]] = {}
        as_linear_classes: dict[type, tuple[bool, Any]] = {}
        for selection in self._by_id.values():
            cls = type(selection.module)
            if cls not in classes:
                had_own = "__call__" in cls.__dict__
                original = next(
                    (
                        base.__dict__["__call__"]
                        for base in cls.__mro__
                        if "__call__" in base.__dict__
                    ),
                    None,
                )
                if not callable(original):
                    raise HierarchicalTraceError(
                        f"module class {cls.__name__} has no callable __call__"
                    )
                classes[cls] = (had_own, original)
            if selection.leaf_kind != EMBEDDING:
                continue
            as_linear_original = next(
                (
                    base.__dict__["as_linear"]
                    for base in cls.__mro__
                    if "as_linear" in base.__dict__
                ),
                None,
            )
            if not callable(as_linear_original):
                continue
            self._as_linear_selections[id(selection.module)] = (
                self._make_as_linear_selection(selection)
            )
            if cls in as_linear_classes:
                continue
            as_linear_classes[cls] = (
                "as_linear" in cls.__dict__,
                as_linear_original,
            )
        try:
            for cls, (had_own, original) in classes.items():
                dispatcher = self._make_dispatcher(cls, original)
                try:
                    cls.__call__ = dispatcher
                except (AttributeError, TypeError) as exc:
                    raise HierarchicalTraceError(
                        f"cannot intercept module class {cls.__name__}: {exc}"
                    ) from exc
                self._patched.append((cls, had_own, original))
            for cls, (had_own, original) in as_linear_classes.items():
                dispatcher = self._make_as_linear_dispatcher(cls, original)
                try:
                    cls.as_linear = dispatcher
                except (AttributeError, TypeError) as exc:
                    raise HierarchicalTraceError(
                        f"cannot intercept as_linear on module class {cls.__name__}: {exc}"
                    ) from exc
                self._patched_as_linear.append((cls, had_own, original))
        except BaseException:
            self.detach()
            raise

    def _make_as_linear_selection(self, selection: _Selection) -> _Selection:
        module = selection.module
        quantized = (
            self._capture.include_leaf_quantization and _looks_quantized(module)
        )
        leaf_kind = QUANTIZED_LINEAR if quantized else LMHEAD
        path = f"{selection.path}.as_linear" if selection.path else "as_linear"
        return _Selection(
            path=path,
            kind=leaf_kind,
            module=module,
            module_id=selection.module_id,
            module_stack=selection.module_stack,
            leaf_kind=leaf_kind,
            quant_path=selection.path,
        )

    def _make_dispatcher(self, cls: type, original: Any) -> Any:
        capture = self._capture
        by_id = self._by_id

        def __call__(module: Any, *args: Any, **kwargs: Any) -> Any:
            # Only intercept direct calls on the exact class being dispatched.
            # A subclass calling super().__call__ must not be captured a second
            # time through the patched base-class dispatcher.
            if type(module) is not cls:
                return original(module, *args, **kwargs)
            selection = by_id.get(id(module))
            if selection is None:
                return original(module, *args, **kwargs)
            return capture.invoke(selection, module, original, args, kwargs)

        return __call__

    def _make_as_linear_dispatcher(self, cls: type, original: Any) -> Any:
        capture = self._capture
        by_id = self._by_id
        as_linear_selections = self._as_linear_selections

        def as_linear(module: Any, *args: Any, **kwargs: Any) -> Any:
            if type(module) is not cls:
                return original(module, *args, **kwargs)
            selection = by_id.get(id(module))
            if selection is None:
                return original(module, *args, **kwargs)
            derived = as_linear_selections.get(id(module))
            if derived is None:
                return original(module, *args, **kwargs)
            return capture.invoke(derived, module, original, args, kwargs)

        return as_linear

    def detach(self) -> None:
        while self._patched_as_linear:
            cls, had_own, original = self._patched_as_linear.pop()
            if had_own:
                cls.as_linear = original
            else:
                try:
                    delattr(cls, "as_linear")
                except AttributeError:
                    pass
        while self._patched:
            cls, had_own, original = self._patched.pop()
            if had_own:
                cls.__call__ = original
            else:
                try:
                    delattr(cls, "__call__")
                except AttributeError:
                    pass


class _StepCapture:
    """Records spans and synthetic leaf operators for one step."""

    def __init__(
        self,
        *,
        adapter: Any | None,
        table: _ValueTable,
        include_leaf_quantization: bool,
    ) -> None:
        self.adapter = adapter
        self.table = table
        self.include_leaf_quantization = include_leaf_quantization
        self.operators: list[OperatorRecord] = []
        self.spans: list[_Span] = []
        self._frames: dict[int, list[_Frame]] = {}

    def invoke(
        self,
        selection: _Selection,
        module: Any,
        original: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        frame = self._enter(selection, module, args, kwargs)
        try:
            result = original(module, *args, **kwargs)
        except BaseException:
            self._pop_frame(module, frame)
            raise
        self._exit(selection, module, frame, result)
        return result

    def _enter(
        self,
        selection: _Selection,
        module: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> _Frame:
        input_arrays = list(_iter_arrays(args)) + list(_iter_arrays(kwargs))
        _call_eval(self.adapter, input_arrays)
        input_ids: list[int] = []
        quant: _QuantizedLeaf | None = None
        if selection.leaf_kind is not None:
            for array in input_arrays:
                input_ids.append(self.table.intern_array(array, role="activation"))
            if (
                selection.leaf_kind
                in (QUANTIZED_LINEAR, QUANTIZED_SWITCH_LINEAR, EMBEDDING)
                and self.include_leaf_quantization
                and _looks_quantized(module)
            ):
                quant = _prepare_quantized_leaf(
                    selection.quant_path
                    if selection.quant_path is not None
                    else selection.path,
                    module,
                    self.adapter,
                    self.table,
                    leaf_kind=selection.leaf_kind,
                )
        frame = _Frame(
            sel=selection,
            start_index=len(self.operators),
            input_ids=input_ids,
            quant=quant,
        )
        self._frames.setdefault(id(module), []).append(frame)
        return frame

    def _pop_frame(self, module: Any, frame: _Frame) -> None:
        stack = self._frames.get(id(module))
        if not stack:
            return
        if stack and stack[-1] is frame:
            stack.pop()
        else:
            try:
                stack.remove(frame)
            except ValueError:
                pass
        if not stack:
            self._frames.pop(id(module), None)

    def _exit(
        self,
        selection: _Selection,
        module: Any,
        frame: _Frame,
        result: Any,
    ) -> None:
        self._pop_frame(module, frame)
        _call_eval(self.adapter, list(_iter_arrays(result)))
        if selection.leaf_kind is not None:
            if not _is_array(result):
                raise HierarchicalTraceError(
                    f"leaf module {selection.path or type(module).__name__} output "
                    f"must be a single tensor, got {type(result).__name__}"
                )
            output_id = self.table.intern_array(result, role="activation")
            self._emit_leaf_op(selection, frame, output_id)
        last_index = len(self.operators) - 1
        if last_index >= frame.start_index:
            self.spans.append(
                _Span(
                    path=selection.path,
                    kind=selection.kind,
                    first_index=frame.start_index,
                    last_index=last_index,
                )
            )

    def _emit_leaf_op(
        self, selection: _Selection, frame: _Frame, output_id: int
    ) -> None:
        op_index = len(self.operators)
        keyword_args: dict[str, Any] = {}
        if frame.quant is not None:
            if selection.leaf_kind == QUANTIZED_SWITCH_LINEAR:
                if len(frame.input_ids) < 2:
                    raise HierarchicalTraceError(
                        f"QuantizedSwitchLinear leaf {selection.path!r} "
                        f"received {len(frame.input_ids)} tensor input(s); "
                        "expected at least 2 (x and expert indices)"
                    )
                positional = (
                    *(TensorRef(vid) for vid in frame.input_ids),
                    TensorRef(frame.quant.weight_id),
                )
            else:
                if not frame.input_ids:
                    raise HierarchicalTraceError(
                        f"quantized leaf {selection.path!r} received no tensor input"
                    )
                if len(frame.input_ids) != 1:
                    raise HierarchicalTraceError(
                        f"quantized leaf {selection.path!r} received "
                        f"{len(frame.input_ids)} tensor inputs; unrecognized "
                        "multi-input quantized modules fail closed and are "
                        "only supported for QuantizedSwitchLinear leaves"
                    )
                positional = (
                    TensorRef(frame.input_ids[0]),
                    TensorRef(frame.quant.weight_id),
                )
            if frame.quant.bias_id is not None:
                keyword_args["bias"] = TensorRef(frame.quant.bias_id)
        else:
            positional = tuple(TensorRef(vid) for vid in frame.input_ids)
        self.operators.append(
            OperatorRecord(
                id=op_index,
                execution_index=op_index,
                namespace="mlx",
                op=selection.leaf_kind or LINEAR,
                overload="module",
                positional_args=positional,
                keyword_args=keyword_args,
                result=TensorRef(output_id),
                module_stack=selection.module_stack,
            )
        )


# -- quantized leaf attachment --------------------------------------------


def _qualified_name(path: str, attribute: str) -> str:
    return f"{path}.{attribute}" if path else attribute


def _prepare_quantized_leaf(
    path: str,
    module: Any,
    adapter: Any | None,
    table: _ValueTable,
    *,
    leaf_kind: str | None = None,
) -> _QuantizedLeaf:
    label = path or type(module).__name__
    mode = _safe_getattr(module, "mode")
    if mode == "affine":
        return _prepare_affine_quantized_leaf(
            path, module, adapter, table, leaf_kind=leaf_kind
        )
    if isinstance(mode, str) and mode in _MLX_MICROSCALING_MODE_SCHEMES:
        return _prepare_microscaling_quantized_leaf(
            path, module, adapter, table, leaf_kind=leaf_kind
        )
    raise HierarchicalTraceError(
        f"quantized leaf {label!r}: unsupported mode {mode!r}; expected "
        "'affine', 'mxfp4', 'mxfp8' or 'nvfp4'"
    )


def _prepare_affine_quantized_leaf(
    path: str,
    module: Any,
    adapter: Any | None,
    table: _ValueTable,
    *,
    leaf_kind: str | None = None,
) -> _QuantizedLeaf:
    label = path or type(module).__name__
    bits = _safe_getattr(module, "bits")
    group_size = _safe_getattr(module, "group_size")
    weight = _safe_getattr(module, "weight")
    scales = _safe_getattr(module, "scales")
    biases = _safe_getattr(module, "biases")

    if type(bits) is not int or bits not in _MLX_BITS:
        raise HierarchicalTraceError(
            f"quantized leaf {label!r}: unsupported bits {bits!r}; MLX affine "
            "requires bits in (2, 3, 4, 5, 6, 8)"
        )
    if type(group_size) is not int or group_size not in _MLX_GROUP_SIZES:
        raise HierarchicalTraceError(
            f"quantized leaf {label!r}: unsupported group_size {group_size!r}; "
            "MLX affine requires group_size in (32, 64, 128)"
        )
    missing = [
        name
        for name, value in (
            ("weight", weight),
            ("scales", scales),
            ("biases", biases),
        )
        if not _is_array(value)
    ]
    if missing:
        raise HierarchicalTraceError(
            f"quantized leaf {label!r}: missing or non-tensor "
            + ", ".join(missing)
            + "; MLX affine quantization requires weight, scales and biases"
        )

    weight_np, weight_dtype = convert.to_numpy(weight, mx=adapter)
    if weight_dtype != "uint32":
        raise HierarchicalTraceError(
            f"quantized leaf {label!r}: packed weight dtype must be uint32, got "
            f"{weight_dtype!r}"
        )
    if weight_np.ndim >= 1:
        packed_logical_shape = (
            *tuple(int(dim) for dim in weight_np.shape[:-1]),
            (int(weight_np.shape[-1]) * 32) // bits,
        )
        if leaf_kind == QUANTIZED_LINEAR and len(packed_logical_shape) != 2:
            raise HierarchicalTraceError(
                f"quantized leaf {label!r}: weight logical shape "
                f"{packed_logical_shape} must be rank 2 (2D) "
                "[out_features, in_features]; multi-expert/MoE quantized "
                "leaves require QuantizedSwitchLinear"
            )
        if leaf_kind == QUANTIZED_SWITCH_LINEAR and len(packed_logical_shape) != 3:
            raise HierarchicalTraceError(
                f"quantized leaf {label!r}: weight logical shape "
                f"{packed_logical_shape} must be rank 3 (3D) "
                "[experts, out_features, in_features] for QuantizedSwitchLinear"
            )
    try:
        codes = unpack_mlx_uint32_weight(weight_np, bits=bits)
    except ValueError as exc:
        raise HierarchicalTraceError(
            f"quantized leaf {label!r}: cannot unpack MLX affine weight: {exc}"
        ) from exc
    logical_shape = tuple(int(dim) for dim in codes.shape)
    if leaf_kind == QUANTIZED_LINEAR and len(logical_shape) != 2:
        raise HierarchicalTraceError(
            f"quantized leaf {label!r}: weight logical shape {logical_shape} must "
            "be rank 2 (2D) [out_features, in_features]; multi-expert/MoE "
            "quantized leaves require QuantizedSwitchLinear"
        )
    if leaf_kind == QUANTIZED_SWITCH_LINEAR and len(logical_shape) != 3:
        raise HierarchicalTraceError(
            f"quantized leaf {label!r}: weight logical shape {logical_shape} must "
            "be rank 3 (3D) [experts, out_features, in_features] for "
            "QuantizedSwitchLinear"
        )
    if not logical_shape or logical_shape[-1] % group_size != 0:
        raise HierarchicalTraceError(
            f"quantized leaf {label!r}: logical shape {logical_shape} is not "
            f"divisible by group_size {group_size}"
        )
    expected_parameter_shape = (
        *logical_shape[:-1],
        logical_shape[-1] // group_size,
    )

    scales_np, scales_dtype = convert.to_numpy(scales, mx=adapter)
    biases_np, biases_dtype = convert.to_numpy(biases, mx=adapter)
    for parameter_name, parameter_dtype in (
        ("scales", scales_dtype),
        ("biases", biases_dtype),
    ):
        if parameter_dtype not in _PARAMETER_DTYPES:
            raise HierarchicalTraceError(
                f"quantized leaf {label!r}: {parameter_name} dtype "
                f"{parameter_dtype!r} is unsupported; expected float32, float16 "
                "or bfloat16"
            )
    if (
        tuple(scales_np.shape) != expected_parameter_shape
        or tuple(biases_np.shape) != expected_parameter_shape
    ):
        raise HierarchicalTraceError(
            f"quantized leaf {label!r}: scales/biases shapes "
            f"{tuple(scales_np.shape)}/{tuple(biases_np.shape)} do not match "
            f"expected parameter shape {expected_parameter_shape}"
        )

    scheme = f"mlx-affine-uint{bits}/v1"
    storage_dtype = MLX_AFFINE_SCHEMES[scheme]
    scale_id = table.intern_numpy(
        scales_np,
        scales_dtype,
        role="parameter",
        qualified_name=_qualified_name(path, "scales"),
        cache_key=(path, "scales"),
    )
    bias_id = table.intern_numpy(
        biases_np,
        biases_dtype,
        role="parameter",
        qualified_name=_qualified_name(path, "biases"),
        cache_key=(path, "biases"),
    )
    weight_id = table.intern_numpy(
        codes,
        storage_dtype,
        role="parameter",
        qualified_name=_qualified_name(path, "weight"),
        cache_key=(path, "weight_codes"),
    )
    spec = QuantizationSpec(
        logical_shape=logical_shape,
        scale_value_id=scale_id,
        bias_value_id=bias_id,
        granularity="per_group",
        axis=len(logical_shape) - 1,
        group_size=group_size,
        scheme=scheme,
        storage_dtype=storage_dtype,
    )
    low, high = spec.code_range
    if codes.size and (np.any(codes < low) or np.any(codes > high)):
        raise HierarchicalTraceError(
            f"quantized leaf {label!r}: logical codes fall outside the "
            f"{scheme} range [{low}, {high}]"
        )
    table.set_quantization(weight_id, spec)
    unquantized_bias_id = _prepare_unquantized_bias(path, module, adapter, table, label)
    return _QuantizedLeaf(weight_id=weight_id, bias_id=unquantized_bias_id, spec=spec)


def _weight_rank_error(
    label: str, shape: tuple[int, ...], expected_rank: int
) -> HierarchicalTraceError:
    if expected_rank == 3:
        return HierarchicalTraceError(
            f"quantized leaf {label!r}: weight logical shape {shape} must be "
            "rank 3 (3D) [experts, out_features, in_features] for "
            "QuantizedSwitchLinear"
        )
    return HierarchicalTraceError(
        f"quantized leaf {label!r}: weight logical shape {shape} must be rank 2 "
        "(2D) [out_features, in_features]; multi-expert/MoE quantized leaves "
        "require QuantizedSwitchLinear"
    )


def _prepare_microscaling_quantized_leaf(
    path: str,
    module: Any,
    adapter: Any | None,
    table: _ValueTable,
    *,
    leaf_kind: str | None = None,
) -> _QuantizedLeaf:
    label = path or type(module).__name__
    mode = _safe_getattr(module, "mode")
    scheme = _MLX_MICROSCALING_MODE_SCHEMES[mode]
    bits = _safe_getattr(module, "bits")
    group_size = _safe_getattr(module, "group_size")
    expected_bits = _MLX_MICROSCALING_MODE_BITS[mode]
    expected_group_size = MLX_MICROSCALING_GROUP_SIZE[scheme]
    if type(bits) is not int or bits != expected_bits:
        raise HierarchicalTraceError(
            f"quantized leaf {label!r}: MLX {mode} requires bits "
            f"{expected_bits}, got {bits!r}"
        )
    if type(group_size) is not int or group_size != expected_group_size:
        raise HierarchicalTraceError(
            f"quantized leaf {label!r}: MLX {mode} requires group_size "
            f"{expected_group_size}, got {group_size!r}"
        )
    if leaf_kind == EMBEDDING or type(module).__name__ == "QuantizedEmbedding":
        raise HierarchicalTraceError(
            f"quantized leaf {label!r}: MLX {mode} microscaling is only "
            "supported for QuantizedLinear and QuantizedSwitchLinear, not "
            "QuantizedEmbedding"
        )
    expected_rank = 3 if leaf_kind == QUANTIZED_SWITCH_LINEAR else 2
    weight = _safe_getattr(module, "weight")
    scales = _safe_getattr(module, "scales")
    biases = _safe_getattr(module, "biases")
    missing = [
        name
        for name, value in (("weight", weight), ("scales", scales))
        if not _is_array(value)
    ]
    if missing:
        raise HierarchicalTraceError(
            f"quantized leaf {label!r}: missing or non-tensor "
            + ", ".join(missing)
            + f"; MLX {mode} microscaling requires weight and scales"
        )
    if biases is not None:
        raise HierarchicalTraceError(
            f"quantized leaf {label!r}: MLX {mode} microscaling requires "
            "biases to be absent or None"
        )

    weight_np, weight_dtype = convert.to_numpy(weight, mx=adapter)
    if weight_dtype != "uint32":
        raise HierarchicalTraceError(
            f"quantized leaf {label!r}: packed weight dtype must be uint32, got "
            f"{weight_dtype!r}"
        )
    if weight_np.ndim < 1:
        raise HierarchicalTraceError(
            f"quantized leaf {label!r}: packed weight must have rank >= 1"
        )
    packed_logical_shape = (
        *tuple(int(dim) for dim in weight_np.shape[:-1]),
        (int(weight_np.shape[-1]) * 32) // bits,
    )
    if len(packed_logical_shape) != expected_rank:
        raise _weight_rank_error(label, packed_logical_shape, expected_rank)
    try:
        codes = unpack_mlx_uint32_weight(weight_np, bits=bits)
    except ValueError as exc:
        raise HierarchicalTraceError(
            f"quantized leaf {label!r}: cannot unpack MLX {mode} weight: {exc}"
        ) from exc
    logical_shape = tuple(int(dim) for dim in codes.shape)
    if len(logical_shape) != expected_rank:
        raise _weight_rank_error(label, logical_shape, expected_rank)
    if (
        not logical_shape
        or logical_shape[-1] < 1
        or logical_shape[-1] % group_size != 0
    ):
        raise HierarchicalTraceError(
            f"quantized leaf {label!r}: logical shape {logical_shape} is not "
            f"divisible by group_size {group_size}"
        )
    expected_parameter_shape = (
        *logical_shape[:-1],
        logical_shape[-1] // group_size,
    )

    scales_np, scales_dtype = convert.to_numpy(scales, mx=adapter)
    if scales_dtype != "uint8":
        raise HierarchicalTraceError(
            f"quantized leaf {label!r}: {mode} scales dtype must be uint8 raw "
            f"bytes, got {scales_dtype!r}"
        )
    if tuple(scales_np.shape) != expected_parameter_shape:
        raise HierarchicalTraceError(
            f"quantized leaf {label!r}: scales shape {tuple(scales_np.shape)} "
            f"does not match expected parameter shape {expected_parameter_shape}"
        )
    if mode == "nvfp4":
        if np.any((scales_np & 0x7F) == 0x7F):
            raise HierarchicalTraceError(
                f"quantized leaf {label!r}: nvfp4 scale bytes must not contain "
                "FP8 E4M3 NaN bytes 0x7F/0xFF"
            )
    elif np.any(scales_np == 0xFF):
        raise HierarchicalTraceError(
            f"quantized leaf {label!r}: {mode} E8M0 scale byte 0xFF (NaN) is "
            "not allowed"
        )
    if mode == "mxfp8" and np.any((codes & 0x7F) == 0x7F):
        raise HierarchicalTraceError(
            f"quantized leaf {label!r}: mxfp8 weight codes must not contain "
            "FP8 E4M3 NaN bytes 0x7F/0xFF"
        )

    global_scale = _safe_getattr(module, "global_scale")
    global_scale_np: np.ndarray | None = None
    if global_scale is not None:
        if mode != "nvfp4":
            raise HierarchicalTraceError(
                f"quantized leaf {label!r}: global_scale is only supported for "
                f"nvfp4, not {mode}"
            )
        if not _is_array(global_scale):
            raise HierarchicalTraceError(
                f"quantized leaf {label!r}: global_scale must be an array"
            )
        global_scale_np, global_scale_dtype = convert.to_numpy(
            global_scale, mx=adapter
        )
        if global_scale_dtype != "float32":
            raise HierarchicalTraceError(
                f"quantized leaf {label!r}: global_scale dtype must be float32, "
                f"got {global_scale_dtype!r}"
            )
        if tuple(global_scale_np.shape) != ():
            raise HierarchicalTraceError(
                f"quantized leaf {label!r}: global_scale shape must be (), got "
                f"{tuple(global_scale_np.shape)}"
            )
        if not np.all(np.isfinite(global_scale_np)):
            raise HierarchicalTraceError(
                f"quantized leaf {label!r}: global_scale must be finite"
            )
        if _doctor.probe_mlx_nvfp4_global_scale_capture(adapter) is False:
            mlx_version = getattr(adapter, "__version__", None) or "unknown"
            raise HierarchicalTraceError(
                f"quantized leaf {label!r}: nvfp4 global_scale requires an MLX "
                "build whose mx.quantized_matmul or mx.dequantize accepts "
                "global_scale (MLX >= 0.33.0 with nvfp4 global_scale support); "
                f"the active MLX {mlx_version} build rejects global_scale on "
                "both entry points. Upgrade MLX or remove global_scale from "
                "the module."
            )

    storage_dtype = MLX_MICROSCALING_SCHEMES[scheme]
    scale_wire_dtype = MLX_MICROSCALING_SCALE_DTYPES[scheme]
    scale_id = table.intern_numpy(
        scales_np,
        scale_wire_dtype,
        role="parameter",
        qualified_name=_qualified_name(path, "scales"),
        cache_key=(path, "scales"),
    )
    global_scale_id: int | None = None
    if global_scale_np is not None:
        global_scale_id = table.intern_numpy(
            global_scale_np,
            "float32",
            role="parameter",
            qualified_name=_qualified_name(path, "global_scale"),
            cache_key=(path, "global_scale"),
        )
    weight_id = table.intern_numpy(
        codes,
        storage_dtype,
        role="parameter",
        qualified_name=_qualified_name(path, "weight"),
        cache_key=(path, "weight_codes"),
    )
    spec = QuantizationSpec(
        logical_shape=logical_shape,
        scale_value_id=scale_id,
        bias_value_id=None,
        global_scale_value_id=global_scale_id,
        granularity="per_group",
        axis=len(logical_shape) - 1,
        group_size=group_size,
        scheme=scheme,
        storage_dtype=storage_dtype,
    )
    low, high = spec.code_range
    if codes.size and (np.any(codes < low) or np.any(codes > high)):
        raise HierarchicalTraceError(
            f"quantized leaf {label!r}: logical codes fall outside the "
            f"{scheme} range [{low}, {high}]"
        )
    table.set_quantization(weight_id, spec)
    bias_id = _prepare_unquantized_bias(path, module, adapter, table, label)
    return _QuantizedLeaf(weight_id=weight_id, bias_id=bias_id, spec=spec)


def _prepare_unquantized_bias(
    path: str,
    module: Any,
    adapter: Any | None,
    table: _ValueTable,
    label: str,
) -> int | None:
    unquantized_bias = _safe_getattr(module, "bias")
    if unquantized_bias is None:
        return None
    if not _is_array(unquantized_bias):
        raise HierarchicalTraceError(
            f"quantized leaf {label!r}: bias attribute must be an array"
        )
    bias_np, bias_dtype = convert.to_numpy(unquantized_bias, mx=adapter)
    if bias_dtype not in _PARAMETER_DTYPES:
        raise HierarchicalTraceError(
            f"quantized leaf {label!r}: bias dtype {bias_dtype!r} is "
            "unsupported; expected float32, float16 or bfloat16"
        )
    return table.intern_numpy(
        bias_np,
        bias_dtype,
        role="parameter",
        qualified_name=_qualified_name(path, "bias"),
        cache_key=(path, "bias"),
    )


# -- value interning -------------------------------------------------------


class _ValueTable:
    """Interns arrays into full-capture ``TensorValueRecord`` payloads."""

    def __init__(self, root: Path, adapter: Any | None, device: Device) -> None:
        self.root = root
        self.adapter = adapter
        self.device = device
        self.values: list[TensorValueRecord] = []
        self._index: dict[int, TensorValueRecord] = {}
        self._by_identity: dict[int, int] = {}
        self._keepalive: list[Any] = []
        self._by_cache_key: dict[tuple[str, str], int] = {}
        self._next_id = 0

    def intern_array(
        self,
        array: Any,
        *,
        role: str,
        qualified_name: str | None = None,
        cache_key: tuple[str, str] | None = None,
    ) -> int:
        if cache_key is not None and cache_key in self._by_cache_key:
            value_id = self._by_cache_key[cache_key]
            self._apply_role(self._index[value_id], role, qualified_name)
            return value_id
        identity = id(array)
        if identity in self._by_identity:
            value_id = self._by_identity[identity]
            self._apply_role(self._index[value_id], role, qualified_name)
            if cache_key is not None:
                self._by_cache_key[cache_key] = value_id
            return value_id
        data, dtype = convert.to_numpy(array, mx=self.adapter)
        value_id = self._write_value(
            data, dtype, role=role, qualified_name=qualified_name
        )
        self._by_identity[identity] = value_id
        self._keepalive.append(array)
        if cache_key is not None:
            self._by_cache_key[cache_key] = value_id
        return value_id

    def intern_numpy(
        self,
        data: np.ndarray,
        dtype: str,
        *,
        role: str,
        qualified_name: str | None = None,
        cache_key: tuple[str, str] | None = None,
    ) -> int:
        if cache_key is not None and cache_key in self._by_cache_key:
            value_id = self._by_cache_key[cache_key]
            self._apply_role(self._index[value_id], role, qualified_name)
            return value_id
        value_id = self._write_value(
            data, dtype, role=role, qualified_name=qualified_name
        )
        if cache_key is not None:
            self._by_cache_key[cache_key] = value_id
        return value_id

    def _write_value(
        self,
        data: np.ndarray,
        dtype: str,
        *,
        role: str,
        qualified_name: str | None,
    ) -> int:
        value_id = self._next_id
        self._next_id += 1
        relative = f"tensors/v{value_id:08d}.irtensor"
        path = self.root / relative
        try:
            codec.write_array(path, np.asarray(data), dtype=dtype)
            header = codec.read_header(path)
        except Exception as exc:
            raise HierarchicalTraceError(
                f"cannot write tensor payload for dtype {dtype!r}: {exc}"
            ) from exc
        record = TensorValueRecord(
            id=value_id,
            dtype=header.dtype,
            shape=tuple(header.shape),
            stride=tuple(header.stride),
            device=self.device,
            storage_offset_elements=int(header.storage_offset),
            contiguous=True,
            role=role,
            qualified_name=qualified_name,
            capture=CaptureInfo(mode="full", payload=relative),
        )
        self.values.append(record)
        self._index[value_id] = record
        return value_id

    @staticmethod
    def _apply_role(
        record: TensorValueRecord, role: str, qualified_name: str | None
    ) -> None:
        if role in ("input", "output", "parameter") or record.role in ("activation", "unknown"):
            record.role = role
        if qualified_name and record.qualified_name is None:
            record.qualified_name = qualified_name

    def set_quantization(self, value_id: int, spec: QuantizationSpec) -> None:
        record = self._index.get(value_id)
        if record is None:
            raise HierarchicalTraceError(
                f"cannot attach quantization to unknown value {value_id}"
            )
        record.quantization = spec


# -- step inputs -----------------------------------------------------------


def _prepare_inputs(inputs: Any, table: _ValueTable) -> tuple[list[GraphIO], Any]:
    graph_inputs: list[GraphIO] = []

    def mark(name: str, value: Any) -> None:
        if not _is_array(value):
            return
        value_id = table.intern_array(value, role="input")
        graph_inputs.append(GraphIO(name=name, value=TensorRef(value_id)))

    if isinstance(inputs, Mapping):
        for name, value in inputs.items():
            mark(str(name), value)

        def invoke(model: Any) -> Any:
            return model(**inputs)

        return graph_inputs, invoke
    if _is_array(inputs):
        mark("input_0", inputs)

        def invoke(model: Any) -> Any:
            return model(inputs)

        return graph_inputs, invoke
    if isinstance(inputs, (list, tuple)):
        for index, value in enumerate(inputs):
            mark(f"input_{index}", value)

        def invoke(model: Any) -> Any:
            return model(*inputs)

        return graph_inputs, invoke
    raise HierarchicalTraceError(
        "inputs must be an MLX array, a mapping of keyword arguments, or a "
        f"sequence of arrays, got {type(inputs).__name__}"
    )


# -- manifest / device -----------------------------------------------------


def _normalise_device_type(value: Any, adapter: Any | None = None) -> str:
    if isinstance(value, str):
        name = value.strip().lower()
    else:
        attr = getattr(value, "name", None)
        name = attr if isinstance(attr, str) else str(value)
        name = name.strip().lower()
    if "." in name:
        name = name.rsplit(".", 1)[-1]
    if name == "gpu":
        name = _mlx_gpu_backend(adapter)
    if name in ("cpu", "metal", "cuda"):
        return name
    return "cpu"


def _mlx_gpu_backend(adapter: Any | None) -> str:
    metal = getattr(adapter, "metal", None) if adapter is not None else None
    is_available = getattr(metal, "is_available", None)
    if callable(is_available):
        try:
            if is_available():
                return "metal"
        except Exception:
            pass
    cuda = getattr(adapter, "cuda", None) if adapter is not None else None
    is_available = getattr(cuda, "is_available", None)
    if callable(is_available):
        try:
            if is_available():
                return "cuda"
        except Exception:
            pass
    return "metal" if sys.platform == "darwin" else "cuda"


def _execution_device(adapter: Any | None) -> str:
    if adapter is None:
        return "cpu"
    default_fn = getattr(adapter, "default_device", None)
    if not callable(default_fn):
        return "cpu"
    try:
        device = default_fn()
    except Exception:
        return "cpu"
    if isinstance(device, str):
        raw = device.strip().lower()
        head, sep, tail = raw.partition(":")
        kind = _normalise_device_type(head, adapter)
        if sep and tail.isdigit():
            return f"{kind}:{int(tail)}"
        return kind
    kind = _normalise_device_type(getattr(device, "type", device), adapter)
    index = getattr(device, "index", None)
    if isinstance(index, int):
        return f"{kind}:{index}"
    return kind


def _device_from_string(device: str) -> Device:
    head, sep, tail = device.partition(":")
    index = int(tail) if sep and tail.isdigit() else None
    return Device(type=head or "cpu", index=index)


def _mlx_version(adapter: Any | None) -> str | None:
    if adapter is not None:
        version = getattr(adapter, "__version__", None)
        if isinstance(version, str) and version:
            return version
    try:
        return importlib.metadata.version("mlx")
    except Exception:
        return None


def _mlx_lm_version() -> str | None:
    module = sys.modules.get("mlx_lm")
    if module is not None:
        version = getattr(module, "__version__", None)
        if isinstance(version, str) and version:
            return version
    try:
        return importlib.metadata.version("mlx-lm")
    except Exception:
        return None


def _build_manifest(
    *,
    adapter: Any | None,
    execution_device: str,
    model_name: str,
    seed: int | None,
    has_quantization: bool,
) -> Manifest:
    packages: dict[str, str] = {"numpy": np.__version__}
    mlx_version = _mlx_version(adapter)
    if mlx_version:
        packages["mlx"] = mlx_version
    mlx_lm_version = _mlx_lm_version()
    if mlx_lm_version:
        packages["mlx-lm"] = mlx_lm_version
    return Manifest(
        format=FORMAT,
        format_version=(
            QUANTIZED_FORMAT_VERSION if has_quantization else FORMAT_VERSION
        ),
        inferref_version=INFERREF_VERSION,
        frontend=NamedVersion("mlx", FRONTEND_VERSION),
        reference_framework=NamedVersion("mlx", mlx_version or "unknown"),
        model=ModelInfo(name=model_name),
        execution=Execution(mode="inference", device=execution_device),
        capture=Capture(
            tensor_policy="full",
            source_mapping=False,
            module_mapping=True,
        ),
        source_policy=SourcePolicy(path_mode="relative", embed_source_text=False),
        environment=Environment(
            python=platform.python_version(),
            os=platform.system(),
            architecture=platform.machine(),
            device_name=execution_device,
            packages=packages,
        ),
        determinism=Determinism(
            seed=seed,
            training=False,
            grad_enabled=False,
            autocast=False,
            warnings=(),
        ),
    )


# -- regions ---------------------------------------------------------------


def _build_regions(
    graph: Graph, spans: list[_Span], step_id: str
) -> list[RegionRecord]:
    op_id_by_index = {
        op.execution_index: op.id for op in graph.ops_in_execution_order()
    }
    # Parents open at the same execution index as their first child, so a
    # longer span sorts first; ties then break on path for reproducibility.
    ordered = sorted(spans, key=lambda span: (span.first_index, -span.last_index, span.path))
    regions: list[RegionRecord] = []
    for span in ordered:
        node_ids = [
            op_id_by_index[index]
            for index in range(span.first_index, span.last_index + 1)
            if index in op_id_by_index
        ]
        if not node_ids:
            continue
        inputs, outputs = derive_boundary(graph, node_ids)
        name = (
            f"{WHOLE_MODEL}@{step_id}"
            if span.path == ""
            else f"{span.kind}@{span.path}"
        )
        regions.append(
            RegionRecord(
                id=len(regions),
                name=name,
                node_ids=tuple(node_ids),
                inputs=tuple(inputs),
                outputs=tuple(outputs),
                semantic=Annotation(
                    type="semantic", name=span.kind, confidence=1.0
                ),
                source_ids=(),
                creation_method="module",
            )
        )
    return regions
