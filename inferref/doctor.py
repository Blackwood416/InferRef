"""Environment diagnostics for tracing and accelerator capture."""

from __future__ import annotations

import importlib.metadata
import inspect
import platform
import re
import sys
from dataclasses import dataclass, field
from typing import Any

from inferref.ir.version import INFERREF_VERSION

DOCTOR_FORMAT = "inferref-doctor"
DOCTOR_FORMAT_VERSION = "0.1"

FRONTENDS = ("auto", "pytorch", "mlx", "all")
_DEVICE_PATTERN = r"(?:cpu|cuda|xpu|metal)(?::[0-9]+)?"

#: Static MLX affine contract list; the bit-widths are independent of the build.
MLX_AFFINE_BITS: tuple[int, ...] = (2, 3, 4, 5, 6, 8)
_MLX_QUANTIZE_MODE_SHAPES: dict[str, tuple[int, int]] = {
    "mxfp4": (4, 32),
    "mxfp8": (8, 32),
    "nvfp4": (4, 16),
}


@dataclass(frozen=True)
class DoctorCheck:
    id: str
    status: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)
    remediation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "status": self.status,
            "message": self.message,
            "details": self.details,
            **({"remediation": self.remediation} if self.remediation else {}),
        }


def run_doctor(
    device: str | None = None,
    *,
    verify_plugins: bool = False,
    frontend: str = "auto",
) -> dict[str, Any]:
    """Inspect the core install and optionally require a usable device."""
    requested = _normalise_device(device)
    invalid_device = requested is not None and re.fullmatch(
        _DEVICE_PATTERN, requested
    ) is None
    invalid_frontend = frontend not in FRONTENDS
    checks = [
        DoctorCheck(
            "runtime.python",
            "pass",
            f"{platform.python_implementation()} {platform.python_version()}",
            {"executable": sys.executable},
        ),
        DoctorCheck("runtime.inferref", "pass", f"InferRef {INFERREF_VERSION}"),
    ]
    if invalid_frontend:
        checks.append(
            DoctorCheck(
                "frontend.request",
                "fail",
                f"invalid frontend selection {frontend!r}",
                remediation="Use auto, pytorch, mlx, or all.",
            )
        )
        frontend = "auto"
    if invalid_device:
        checks.append(
            DoctorCheck(
                "device.request",
                "fail",
                f"invalid device specification {requested!r}",
                remediation="Use cpu, cuda[:INDEX], xpu[:INDEX], or metal[:INDEX].",
            )
        )
    try:
        import numpy

        checks.append(DoctorCheck("runtime.numpy", "pass", f"NumPy {numpy.__version__}"))
    except Exception as exc:  # pragma: no cover - core dependency failure
        checks.append(DoctorCheck("runtime.numpy", "fail", str(exc)))

    requested_type = (
        requested.split(":", 1)[0] if requested is not None and not invalid_device else None
    )
    torch_module, torch_error = _probe_torch()
    mlx_state = _probe_mlx()
    frontends_section = _frontends_section(torch_module, mlx_state)

    explicit_torch = frontend in ("pytorch", "all")
    explicit_mlx = frontend in ("mlx", "all")
    auto = frontend == "auto"
    torch_installed = torch_module is not None
    mlx_works = bool(mlx_state["backend_ok"] and mlx_state["backend"])

    def mlx_supports(device_type: str | None) -> bool:
        if not mlx_works or device_type is None:
            return False
        if device_type == "cpu":
            return True
        if device_type == "metal":
            return mlx_state["backend"] == "metal"
        if device_type == "cuda":
            return mlx_state["backend"] == "cuda"
        return False

    if frontend == "pytorch" or frontend == "all":
        torch_responsible = True
    elif frontend == "auto" and requested_type is not None:
        torch_responsible = requested_type != "metal" and torch_installed
    else:
        torch_responsible = False

    if frontend != "mlx":
        if torch_installed:
            torch_requested = (
                requested
                if torch_responsible and requested_type in ("cpu", "cuda", "xpu")
                else None
            )
            checks.extend(_torch_checks(torch_module, torch_requested))
        else:
            if explicit_torch:
                torch_status = "fail"
            elif auto:
                if requested is None or requested_type == "metal" or (
                    requested_type in ("cpu", "cuda") and mlx_supports(requested_type)
                ):
                    torch_status = "warn"
                else:
                    torch_status = "fail"
            else:
                torch_status = "warn"
            checks.append(
                DoctorCheck(
                    "frontend.torch",
                    torch_status,
                    f"PyTorch is unavailable: {torch_error}",
                    remediation=(
                        'Install PyTorch for tracing with: pip install "inferref[torch]" '
                        "(optional for trace/testcase reading)."
                    ),
                )
            )
        if torch_responsible and requested_type == "metal":
            checks.append(
                DoctorCheck(
                    "device.metal.availability",
                    "fail",
                    "device 'metal' is not supported by the PyTorch frontend",
                    remediation=(
                        "Use --frontend mlx or --frontend auto with MLX installed, "
                        "or request cpu/cuda/xpu."
                    ),
                )
            )

    if frontend != "pytorch":
        checks.extend(
            _mlx_checks(
                mlx_state,
                explicit_mlx=explicit_mlx,
                auto=auto,
                requested_type=requested_type,
                torch_responsible=torch_responsible,
                mlx_supports=mlx_supports,
            )
        )

    from inferref.semantic.registry import plugin_descriptors

    for plugin in plugin_descriptors(load=verify_plugins):
        checks.append(
            DoctorCheck(
                f"semantic.plugin.{plugin.name}",
                "pass" if plugin.status == "loaded" else "warn",
                (
                    f"{plugin.distribution or 'unknown distribution'} "
                    f"{plugin.version or ''}: {plugin.status}"
                ).strip(),
                plugin.to_dict(),
                remediation=plugin.error,
            )
        )

    from inferref.contracts import builtin_contracts, contract_plugin_statuses

    checks.append(
        DoctorCheck(
            "contract.registry",
            "pass",
            f"{len(builtin_contracts())} built-in executable contract(s) registered",
        )
    )
    contract_plugins = contract_plugin_statuses(load=verify_plugins)
    for contract_plugin in contract_plugins:
        checks.append(
            DoctorCheck(
                f"contract.plugin.{contract_plugin.entry_point}",
                "pass" if contract_plugin.status == "loaded" else "warn",
                (
                    f"{contract_plugin.distribution or 'unknown distribution'} "
                    f"{contract_plugin.version or ''}: {contract_plugin.status}"
                ).strip(),
                contract_plugin.to_dict(),
                remediation=contract_plugin.error,
            )
        )

    from inferref.comparators import builtin_comparators, comparator_plugin_statuses

    checks.append(
        DoctorCheck(
            "comparator.registry",
            "pass",
            f"{len(builtin_comparators())} built-in comparator(s) registered",
        )
    )
    comparator_plugins = comparator_plugin_statuses(load=verify_plugins)
    for comparator_plugin in comparator_plugins:
        checks.append(
            DoctorCheck(
                f"comparator.plugin.{comparator_plugin.entry_point}",
                "pass" if comparator_plugin.status == "loaded" else "warn",
                (
                    f"{comparator_plugin.distribution or 'unknown distribution'} "
                    f"{comparator_plugin.version or ''}: {comparator_plugin.status}"
                ).strip(),
                comparator_plugin.to_dict(),
                remediation=comparator_plugin.error,
            )
        )

    status = "fail" if any(item.status == "fail" for item in checks) else (
        "warn"
        if requested is None and any(item.status == "warn" for item in checks)
        else "pass"
    )
    return {
        "format": DOCTOR_FORMAT,
        "format_version": DOCTOR_FORMAT_VERSION,
        "status": status,
        "requested_device": requested,
        "requested_frontend": frontend,
        "plugin_verification": verify_plugins,
        "contracts": [plugin.to_dict() for plugin in contract_plugins],
        "comparators": [plugin.to_dict() for plugin in comparator_plugins],
        "frontends": frontends_section,
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "inferref": INFERREF_VERSION,
        },
        "checks": [item.to_dict() for item in checks],
    }


def _normalise_device(device: str | None) -> str | None:
    if device is None or device == "auto":
        return None
    return str(device)


def _probe_torch() -> tuple[Any | None, str | None]:
    try:
        import torch
    except Exception as exc:
        return None, str(exc)
    return torch, None


def _probe_mlx() -> dict[str, Any]:
    mx: Any | None = None
    installed = False
    version: str | None = None
    backend: str | None = None
    backend_ok = False
    error: str | None = None
    try:
        import mlx.core as mx  # type: ignore[no-redef]
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        try:
            import mlx as mlx_wrapper

            installed = True
            wrapper_version = getattr(mlx_wrapper, "__version__", None)
            if isinstance(wrapper_version, str) and wrapper_version:
                version = wrapper_version
        except Exception:
            installed = False
        if version is None:
            try:
                version = importlib.metadata.version("mlx")
            except Exception:
                pass
        if version is not None:
            installed = True
    else:
        installed = True
        mx_version = getattr(mx, "__version__", None)
        version = mx_version if isinstance(mx_version, str) and mx_version else None
        if version is None:
            try:
                version = importlib.metadata.version("mlx")
            except Exception:
                pass
        try:
            assert mx is not None
            device = mx.default_device()
            backend = _normalise_mlx_backend(device, mx)
            backend_ok = backend is not None
            if not backend_ok:
                error = f"unrecognized MLX device {device!r}"
        except Exception as exc:
            backend_ok = False
            error = f"{type(exc).__name__}: {exc}"
    mlx_lm = _probe_mlx_lm()
    return {
        "installed": installed,
        "version": version,
        "backend": backend,
        "backend_ok": backend_ok,
        "mlx_lm_version": mlx_lm["mlx_lm_version"],
        "mlx_lm_import_ok": mlx_lm["mlx_lm_import_ok"],
        "mlx_lm_error": mlx_lm["mlx_lm_error"],
        "error": error,
        "_mx": mx,
    }


def _probe_mlx_lm() -> dict[str, Any]:
    version: str | None = None
    import_ok = False
    error: str | None = None
    try:
        import mlx_lm

        import_ok = True
        module_version = getattr(mlx_lm, "__version__", None)
        if isinstance(module_version, str) and module_version:
            version = module_version
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    if version is None:
        try:
            version = importlib.metadata.version("mlx-lm")
        except Exception:
            pass
    return {
        "mlx_lm_version": version,
        "mlx_lm_import_ok": import_ok,
        "mlx_lm_error": error,
    }


def _normalise_mlx_backend(device: Any, mx_module: Any | None = None) -> str | None:
    if device is None:
        return None
    if isinstance(device, str):
        name = device.strip().lower()
    else:
        raw_type = getattr(device, "type", device)
        attr = getattr(raw_type, "name", None)
        name = attr if isinstance(attr, str) else str(raw_type)
        name = name.strip().lower()
    if "." in name:
        name = name.rsplit(".", 1)[-1]
    if ":" in name:
        name = name.split(":", 1)[0]
    if name == "gpu":
        name = _mlx_gpu_backend(mx_module)
    if name in ("cpu", "metal", "cuda"):
        return name
    return None


def _mlx_gpu_backend(mx_module: Any | None) -> str:
    """Disambiguate MLX's generic ``gpu`` device type."""
    metal = getattr(mx_module, "metal", None) if mx_module is not None else None
    is_available = getattr(metal, "is_available", None)
    if callable(is_available):
        try:
            if is_available():
                return "metal"
        except Exception:
            pass
    cuda = getattr(mx_module, "cuda", None) if mx_module is not None else None
    is_available = getattr(cuda, "is_available", None)
    if callable(is_available):
        try:
            if is_available():
                return "cuda"
        except Exception:
            pass
    return "metal" if sys.platform == "darwin" else "cuda"


def _frontends_section(torch_module: Any | None, mlx_state: dict[str, Any]) -> dict[str, Any]:
    torch_version = getattr(torch_module, "__version__", None) if torch_module else None
    mlx_module = mlx_state.get("_mx") if mlx_state.get("installed") else None
    return {
        "pytorch": {
            "installed": torch_module is not None,
            "version": torch_version,
        },
        "mlx": {
            "installed": mlx_state["installed"],
            "version": mlx_state["version"],
            "backend": mlx_state["backend"],
            "backend_ok": mlx_state["backend_ok"],
            "mlx_lm_version": mlx_state["mlx_lm_version"],
            "capabilities": probe_mlx_capabilities(mlx_module),
        },
    }


def probe_mlx_capabilities(mx: Any | None) -> dict[str, Any]:
    """Probe MLX build capabilities with tiny, exception-safe checks.

    The static affine bit-width contract is always present. Every boolean probe
    is false when ``mx`` is unavailable and any exception raised by a fake or
    partially installed MLX build is contained.
    """
    capabilities: dict[str, Any] = {
        "affine_bits": list(MLX_AFFINE_BITS),
        "mxfp4": False,
        "mxfp8": False,
        "nvfp4": False,
        "nvfp4_global_scale_matmul": False,
    }
    if mx is None:
        return capabilities
    for mode, (bits, group_size) in _MLX_QUANTIZE_MODE_SHAPES.items():
        try:
            capabilities[mode] = _mlx_quantize_mode_supported(
                mx, mode, bits=bits, group_size=group_size
            )
        except Exception:
            capabilities[mode] = False
    try:
        capabilities["nvfp4_global_scale_matmul"] = (
            probe_mlx_nvfp4_global_scale_matmul(mx) is True
        )
    except Exception:
        capabilities["nvfp4_global_scale_matmul"] = False
    return capabilities


def _nvfp4_global_scale_support(mx: Any) -> tuple[bool | None, bool | None]:
    """Probe ``quantized_matmul`` and ``dequantize`` global_scale support."""

    matmul_state = _probe_mlx_global_scale_callable(mx, "quantized_matmul")
    dequantize_state = _probe_mlx_global_scale_callable(mx, "dequantize")
    return matmul_state, dequantize_state


def _probe_mlx_global_scale_callable(mx: Any, name: str) -> bool | None:
    fn = getattr(mx, name, None)
    if not callable(fn):
        return None
    state = _callable_keyword_support(fn, "global_scale")
    if state is not None:
        return state
    return _tiny_nvfp4_global_scale_callable_probe(mx, fn, name)


def probe_mlx_nvfp4_global_scale_matmul(mx: Any | None) -> bool | None:
    """Return tri-state support for ``nvfp4`` ``global_scale`` in MLX.

    ``True`` means ``mx.quantized_matmul`` accepts ``global_scale`` (or, when
    that entry point is not introspectable, ``mx.dequantize`` does); ``False``
    means ``mx.quantized_matmul`` definitively rejects it; ``None`` means a
    duck-typed adapter does not expose enough information to decide.
    """

    if mx is None:
        return None
    matmul_state, dequantize_state = _nvfp4_global_scale_support(mx)
    if matmul_state is not None:
        return matmul_state
    return dequantize_state


def probe_mlx_nvfp4_global_scale_capture(mx: Any | None) -> bool | None:
    """Return tri-state support for capturing nvfp4 ``global_scale`` modules.

    Capture is only rejected when the runtime definitively rejects
    ``global_scale`` on every available entry point; a build that lacks
    ``global_scale`` in ``quantized_matmul`` but supports ``mx.dequantize``
    still captures the descriptor and reference parameter.
    """

    if mx is None:
        return None
    matmul_state, dequantize_state = _nvfp4_global_scale_support(mx)
    if matmul_state is True or dequantize_state is True:
        return True
    if matmul_state is False or dequantize_state is False:
        return False
    return None


def _mlx_quantize_mode_supported(
    mx: Any, mode: str, *, bits: int, group_size: int
) -> bool:
    quantize = getattr(mx, "quantize", None)
    if not callable(quantize):
        return False
    signature_state = _callable_keyword_support(quantize, "mode")
    if signature_state is False:
        return False
    docstring_state = _docstring_mode_support(quantize, mode)
    probe = _tiny_quantize_mode_probe(
        mx, quantize, mode, bits=bits, group_size=group_size
    )
    if probe is not None:
        return probe
    if docstring_state is not None:
        return docstring_state
    return signature_state is True


def _callable_keyword_support(fn: Any, keyword: str) -> bool | None:
    if not callable(fn):
        return False
    signature_state = _signature_keyword_state(fn, keyword)
    if signature_state is not None:
        return signature_state
    docstring_params = _docstring_signature_parameters(fn)
    if docstring_params is not None:
        return keyword in docstring_params
    docstring_mention = _docstring_keyword_mention(fn, keyword)
    if docstring_mention is not None:
        return docstring_mention
    return None


def _signature_keyword_state(fn: Any, keyword: str) -> bool | None:
    try:
        signature = inspect.signature(fn)
    except Exception:
        return None
    parameter = signature.parameters.get(keyword)
    if parameter is not None:
        if parameter.kind is inspect.Parameter.POSITIONAL_ONLY:
            return False
        return True
    if any(
        item.kind is inspect.Parameter.VAR_KEYWORD
        for item in signature.parameters.values()
    ):
        return None
    return False


def _docstring_signature_parameters(fn: Any) -> set[str] | None:
    try:
        docstring = inspect.getdoc(fn)
    except Exception:
        return None
    if not docstring:
        return None
    first_line = next(
        (line.strip() for line in docstring.splitlines() if line.strip()), ""
    )
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_.]*\s*\(", first_line):
        return None
    open_index = first_line.find("(")
    depth = 0
    close_index = -1
    for index, character in enumerate(first_line[open_index:], open_index):
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
            if depth == 0:
                close_index = index
                break
    if close_index < 0:
        return None
    inner = first_line[open_index + 1 : close_index]
    parts: list[str] = []
    current: list[str] = []
    bracket_depth = 0
    for character in inner:
        if character in "([{":
            bracket_depth += 1
        elif character in ")]}":
            bracket_depth -= 1
        if character == "," and bracket_depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(character)
    if current:
        parts.append("".join(current))
    names: set[str] = set()
    for part in parts:
        candidate = part.strip()
        if not candidate or candidate in ("/", "*"):
            continue
        if candidate.startswith("**"):
            candidate = candidate[2:].strip()
        elif candidate.startswith("*"):
            candidate = candidate[1:].strip()
        name = re.split(r"[:=\s]", candidate, maxsplit=1)[0].strip()
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            names.add(name)
    return names or None


def _docstring_keyword_mention(fn: Any, keyword: str) -> bool | None:
    try:
        docstring = inspect.getdoc(fn) or ""
    except Exception:
        return None
    if not docstring:
        return None
    escaped = re.escape(keyword)
    if re.search(
        rf"\b(?:no|not|without|unsupported)\b[^\n]{{0,40}}\b{escaped}\b",
        docstring,
        re.IGNORECASE,
    ):
        return False
    if re.search(rf"\b{escaped}\b", docstring):
        return True
    return None


def _docstring_mode_support(fn: Any, mode: str) -> bool | None:
    try:
        docstring = inspect.getdoc(fn) or ""
    except Exception:
        return None
    if not docstring:
        return None
    escaped = re.escape(mode)
    if re.search(
        rf"\b(?:no|not|without|unsupported)\b[^\n]{{0,40}}\b{escaped}\b",
        docstring,
        re.IGNORECASE,
    ):
        return False
    if re.search(rf"\b{escaped}\b", docstring):
        return True
    lowered = docstring.lower()
    if "quantiz" in lowered and "mode" in lowered:
        return False
    return None


def _tiny_array(mx: Any, values: Any, dtype_name: str) -> Any | None:
    array_fn = getattr(mx, "array", None)
    if not callable(array_fn):
        return None
    dtype = getattr(mx, dtype_name, None)
    try:
        if dtype is not None:
            return array_fn(values, dtype=dtype)
        return array_fn(values)
    except Exception:
        try:
            return array_fn(values)
        except Exception:
            return None


def _tiny_quantize_mode_probe(
    mx: Any, quantize: Any, mode: str, *, bits: int, group_size: int
) -> bool | None:
    values = [[1.0] * group_size for _ in range(2)]
    weight = _tiny_array(mx, values, "float32")
    if weight is None:
        weight = values
    try:
        result = quantize(weight, group_size=group_size, bits=bits, mode=mode)
    except Exception as exc:
        if _mode_error_is_unsupported(exc, mode):
            return False
        return None
    if result is None:
        return None
    if isinstance(result, tuple) and len(result) < 2:
        return None
    return True


def _mode_error_is_unsupported(exc: Exception, mode: str) -> bool:
    message = str(exc).lower()
    mode_lower = mode.lower()
    if isinstance(exc, (TypeError, ValueError)) and (
        "mode" in message or mode_lower in message
    ):
        return True
    if mode_lower in message and any(
        token in message
        for token in ("support", "invalid", "unknown", "not ", "no ")
    ):
        return True
    return any(
        token in message
        for token in (
            "unsupported quantization mode",
            "unknown quantization mode",
            "invalid quantization mode",
        )
    )


def _tiny_nvfp4_global_scale_callable_probe(
    mx: Any, fn: Any, name: str
) -> bool | None:
    input_array = _tiny_array(mx, [[1.0] * 16], "float32")
    weight = _tiny_array(mx, [[0, 0]], "uint32")
    scales = _tiny_array(mx, [[0x38]], "uint8")
    global_scale = _tiny_array(mx, 1.0, "float32")
    if input_array is None:
        input_array = [[1.0] * 16]
    if weight is None:
        weight = [[0, 0]]
    if scales is None:
        scales = [[0x38]]
    if global_scale is None:
        global_scale = 1.0
    try:
        if name == "quantized_matmul":
            fn(
                input_array,
                weight,
                scales=scales,
                biases=None,
                transpose=True,
                group_size=16,
                bits=4,
                mode="nvfp4",
                global_scale=global_scale,
            )
        else:
            dtype = getattr(mx, "float32", None)
            fn(
                weight,
                scales=scales,
                biases=None,
                group_size=16,
                bits=4,
                mode="nvfp4",
                global_scale=global_scale,
                dtype=dtype,
            )
    except Exception as exc:
        return _keyword_probe_error_state(exc, "global_scale")
    return True


def _keyword_probe_error_state(exc: Exception, keyword: str) -> bool | None:
    message = str(exc).lower()
    escaped = re.escape(keyword.lower())
    patterns = (
        rf"(?:unexpected|unrecognized|unknown|unsupported)\s+keyword"
        rf"(?:\s+argument)?\s*[:=]?\s*['\"]?{escaped}['\"]?",
        rf"keyword(?:\s+argument)?\s*['\"]?{escaped}['\"]?\s+"
        rf"(?:is\s+)?(?:not\s+supported|unsupported|unknown|invalid|unexpected)",
        rf"no\s+argument\s+named\s+['\"]?{escaped}['\"]?",
        rf"(?:does\s+not|doesn't|do\s+not|don't)\s+accept\s+"
        rf"(?:the\s+)?(?:keyword\s+)?(?:argument\s+)?['\"]?{escaped}['\"]?",
        rf"['\"]?{escaped}['\"]?\s+is\s+not\s+(?:a\s+)?"
        rf"(?:supported|valid|recognized)\s+keyword",
    )
    if any(re.search(pattern, message) for pattern in patterns):
        return False
    return None


def _mlx_checks(
    mlx_state: dict[str, Any],
    *,
    explicit_mlx: bool,
    auto: bool,
    requested_type: str | None,
    torch_responsible: bool,
    mlx_supports: Any,
) -> list[DoctorCheck]:
    checks: list[DoctorCheck] = []
    if mlx_state["installed"] and mlx_state["backend_ok"]:
        checks.append(
            DoctorCheck(
                "frontend.mlx",
                "pass",
                f"MLX {mlx_state['version'] or 'unknown'} ({mlx_state['backend']})",
                {"version": mlx_state["version"], "backend": mlx_state["backend"]},
            )
        )
    elif mlx_state["installed"]:
        checks.append(
            DoctorCheck(
                "frontend.mlx",
                "fail" if explicit_mlx else "warn",
                "MLX is installed but its backend is unavailable: "
                f"{mlx_state['error'] or 'unknown error'}",
                remediation=(
                    'Install a working MLX backend, e.g. pip install "inferref[mlx]" '
                    "(pulls mlx-cpu on Windows/Linux)."
                ),
            )
        )
    else:
        checks.append(
            DoctorCheck(
                "frontend.mlx",
                "fail" if explicit_mlx else "warn",
                f"MLX is unavailable: {mlx_state['error'] or 'not installed'}",
                remediation=(
                    'Install MLX for tracing with: pip install "inferref[mlx]" '
                    "(requires Python >= 3.11; optional for trace/testcase reading)."
                ),
            )
        )

    if mlx_state.get("mlx_lm_version") or mlx_state.get("mlx_lm_import_ok"):
        if mlx_state.get("mlx_lm_import_ok"):
            checks.append(
                DoctorCheck(
                    "frontend.mlx_lm",
                    "pass",
                    f"mlx-lm {mlx_state.get('mlx_lm_version') or 'unknown'}",
                )
            )
        else:
            checks.append(
                DoctorCheck(
                    "frontend.mlx_lm",
                    "warn",
                    f"mlx-lm {mlx_state.get('mlx_lm_version') or ''} is installed "
                    f"but not importable: {mlx_state.get('mlx_lm_error')}".strip(),
                    remediation=(
                        "mlx-lm requires a POSIX environment and is unsupported on "
                        'Windows; install with pip install "inferref[mlx-lm]" on '
                        "macOS/Linux."
                    ),
                )
            )

    mlx_works = bool(mlx_state["backend_ok"] and mlx_state["backend"])
    if not mlx_works:
        if requested_type == "metal" and not torch_responsible:
            checks.append(
                DoctorCheck(
                    "device.metal.availability",
                    "fail",
                    "device 'metal' requires a working MLX Metal backend: "
                    f"{mlx_state['error'] or 'MLX is unavailable'}",
                    remediation='Install MLX with Metal support (macOS) or pip install "inferref[mlx]".',
                )
            )
        return checks

    backend = mlx_state["backend"]
    if requested_type == "metal":
        if mlx_supports("metal"):
            if not torch_responsible:
                checks.append(
                    DoctorCheck(
                        "device.metal.availability",
                        "pass",
                        "MLX Metal backend is available",
                        {"frontend": "mlx", "backend": "metal"},
                    )
                )
        elif not torch_responsible:
            checks.append(
                DoctorCheck(
                    "device.metal.availability",
                    "fail",
                    f"MLX backend {backend!r} does not support device 'metal'",
                )
            )
    elif requested_type in ("cpu", "cuda", "xpu") and not mlx_supports(requested_type):
        mlx_required = explicit_mlx or (auto and not torch_responsible)
        if mlx_required:
            checks.append(
                DoctorCheck(
                    f"device.mlx.{requested_type}.availability",
                    "fail",
                    f"MLX backend {backend!r} does not support device "
                    f"{requested_type!r}",
                )
            )

    required_device = (
        requested_type is not None
        and (
            explicit_mlx
            or (auto and not torch_responsible)
        )
        and (
            requested_type == backend
            or (requested_type == "cpu" and mlx_supports("cpu"))
            or mlx_supports(requested_type)
        )
    )
    mx_module = mlx_state.get("_mx")
    if mx_module is None:
        try:
            import mlx.core as imported_mx

            mx_module = imported_mx
        except Exception:
            mx_module = None
    if mx_module is None or not callable(getattr(mx_module, "array", None)) or not callable(
        getattr(mx_module, "eval", None)
    ):
        checks.append(
            DoctorCheck(
                f"device.mlx.{backend}.smoke",
                "warn",
                f"MLX backend {backend} reported available (smoke API unavailable)",
                {"frontend": "mlx", "backend": backend},
            )
        )
    else:
        try:
            _mlx_smoke(mx_module)
        except Exception as exc:
            checks.append(
                DoctorCheck(
                    f"device.mlx.{backend}.smoke",
                    "fail" if required_device else "warn",
                    f"{type(exc).__name__}: {exc}",
                )
            )
        else:
            checks.append(
                DoctorCheck(
                    f"device.mlx.{backend}.smoke",
                    "pass",
                    f"MLX allocation, arithmetic, eval and host copy passed on {backend}",
                    {"frontend": "mlx", "backend": backend},
                )
            )
    if backend == "metal" and requested_type == "metal" and torch_responsible:
        checks.append(
            DoctorCheck(
                "device.mlx.metal.smoke",
                "pass",
                "MLX Metal backend is available",
                {"frontend": "mlx", "backend": "metal"},
            )
        )
    return checks


def _mlx_smoke(mx: Any) -> None:
    if mx is None:
        raise RuntimeError("MLX module is unavailable")
    array_fn = getattr(mx, "array", None)
    eval_fn = getattr(mx, "eval", None)
    float32 = getattr(mx, "float32", None)
    if not callable(array_fn) or not callable(eval_fn):
        raise RuntimeError("MLX module lacks array/eval operations")
    if float32 is not None:
        value = array_fn([1.0, 2.0, 3.0], dtype=float32)
    else:
        value = array_fn([1.0, 2.0, 3.0])
    result = value * 2 + 1
    eval_fn(result)
    try:
        import numpy

        host = numpy.asarray(result)
        if not numpy.allclose(host, [3.0, 5.0, 7.0]):
            raise RuntimeError("MLX host materialization returned incorrect values")
    except ImportError:  # pragma: no cover - numpy is a core dependency
        pass


def _torch_checks(torch: Any, requested: str | None) -> list[DoctorCheck]:
    from inferref.frontend.pytorch.accelerator import (
        accelerator_info,
        materialize_to_host,
        synchronize_device,
    )

    checks = [DoctorCheck("frontend.torch", "pass", f"PyTorch {torch.__version__}")]
    private_apis = {
        "TorchDispatchMode": "torch.utils._python_dispatch",
        "StorageWeakRef": "torch.multiprocessing.reductions",
    }
    missing = []
    for symbol, module_name in private_apis.items():
        try:
            module = __import__(module_name, fromlist=[symbol])
            getattr(module, symbol)
        except Exception as exc:
            missing.append(f"{symbol}: {exc}")
    checks.append(
        DoctorCheck(
            "frontend.private_apis",
            "fail" if missing else "pass",
            "; ".join(missing) if missing else "required dispatch APIs are present",
        )
    )

    requested_type = torch.device(requested).type if requested else None
    for device_type in ("cpu", "cuda", "xpu"):
        info = accelerator_info(device_type)
        required = requested_type == device_type
        if not info.available:
            checks.append(
                DoctorCheck(
                    f"device.{device_type}.availability",
                    "fail" if required else "warn",
                    info.reason or f"{device_type} is unavailable",
                    info.to_dict(),
                )
            )
            continue
        dev_names_str = f" ({', '.join(info.device_names)})" if info.device_names else ""
        checks.append(
            DoctorCheck(
                f"device.{device_type}.availability",
                "pass",
                f"{info.device_count} device(s) available{dev_names_str}",
                info.to_dict(),
            )
        )
        if required or device_type == "cpu":
            target = requested if required and requested is not None else "cpu"
            try:
                value = torch.arange(8, device=target, dtype=torch.float32)
                result = value.mul(3).add(1)
                synchronize_device(result.device)
                host = materialize_to_host(result)
                expected = torch.arange(8, dtype=torch.float32).mul(3).add(1)
                if not torch.equal(host, expected):
                    raise RuntimeError("host materialization returned incorrect values")
            except Exception as exc:
                checks.append(
                    DoctorCheck(
                        f"device.{device_type}.smoke",
                        "fail",
                        f"{type(exc).__name__}: {exc}",
                    )
                )
            else:
                checks.append(
                    DoctorCheck(
                        f"device.{device_type}.smoke",
                        "pass",
                        f"allocation, arithmetic, synchronize and host copy passed on {target}",
                    )
                )

    if requested_type not in {"cpu", "cuda", "xpu", None}:
        checks.append(
            DoctorCheck(
                f"device.{requested_type}.availability",
                "fail",
                f"unsupported doctor device type {requested_type!r}",
            )
        )
    return checks


def render_doctor(report: dict[str, Any]) -> str:
    lines = [f"InferRef doctor: {report['status'].upper()}"]
    for check in report["checks"]:
        lines.append(f"  {check['status'].upper():4s}  {check['id']}: {check['message']}")
        if check.get("remediation"):
            lines.append(f"        {check['remediation']}")
    return "\n".join(lines)
