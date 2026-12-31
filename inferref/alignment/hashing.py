"""Content-addressing helpers for Alignment sessions.

The alignment format deliberately hashes *content* rather than filesystem
metadata.  This module is kept independent from the rest of the alignment
implementation so callers such as the Agent and the CLI can use the same
digest rules without importing the session store.

Two details are important here:

* tree hashes include a canonical, sorted manifest and the bytes of every
  regular file; symlinks and special files are rejected instead of silently
  following them;
* adapter hashes are made from the validated public adapter definition.  The
  values of configured environment variables are never part of that
  definition (only their names are retained).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING, Any

from inferref.errors import InferRefError
from inferref.ir.paths import PathBoundaryError, resolve_contained_path

if TYPE_CHECKING:
    from inferref.ir.package import TracePackage

BINARY_FINGERPRINT_FORMAT = "inferref-binary-fingerprint/v1"
_BINARY_HASH_CACHE_MAX_ENTRIES = 1024
_BINARY_HASH_SAMPLE_BYTES = 64 * 1024
_BINARY_HASH_CACHE: OrderedDict[tuple[str, int, int, int, str], str] = OrderedDict()
_BINARY_HASH_CACHE_LOCK = threading.Lock()


class HashingError(InferRefError, ValueError):
    """Raised when a path cannot be hashed safely."""


def canonical_json(value: Any) -> bytes:
    """Encode JSON using the alignment canonical representation.

    ``allow_nan=False`` matters: NaN and infinities do not have a portable
    JSON meaning and accepting them would allow two implementations to hash
    the same logical record differently.
    """

    try:
        text = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise HashingError(f"value is not canonical JSON: {exc}") from exc
    return text.encode("utf-8")


def canonical_json_sha256(value: Any) -> str:
    """Return the SHA-256 digest of :func:`canonical_json`."""

    return hashlib.sha256(canonical_json(value)).hexdigest()


# Friendly aliases used by integrations which predate the explicit
# ``canonical_json`` name.
canonical_sha256 = canonical_json_sha256
hash_json = canonical_json_sha256


def sha256_bytes(data: bytes | bytearray | memoryview) -> str:
    """Hash a byte sequence."""

    return hashlib.sha256(bytes(data)).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Hash one regular file without following a symlink."""

    candidate = Path(path)
    try:
        stat = candidate.lstat()
    except OSError as exc:
        raise HashingError(f"cannot stat file {candidate}: {exc}") from exc
    if not _is_regular_stat(stat):
        if _is_symlink_stat(stat):
            raise HashingError(f"refusing to hash symlink: {candidate}")
        raise HashingError(f"expected a regular file: {candidate}")

    digest = hashlib.sha256()
    try:
        with candidate.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise HashingError(f"cannot read file {candidate}: {exc}") from exc
    return digest.hexdigest()


def _is_symlink_stat(stat: os.stat_result) -> bool:
    # ``stat.S_ISLNK`` is intentionally avoided here so this module remains
    # tiny; mode's file-type bits are stable on all supported platforms.
    return (stat.st_mode & 0o170000) == 0o120000


def _is_regular_stat(stat: os.stat_result) -> bool:
    return (stat.st_mode & 0o170000) == 0o100000


def _safe_tree_root(path: str | Path) -> Path:
    candidate = Path(path)
    try:
        stat = candidate.lstat()
    except OSError as exc:
        raise HashingError(f"cannot stat tree {candidate}: {exc}") from exc
    if _is_symlink_stat(stat):
        raise HashingError(f"refusing to hash symlink tree root: {candidate}")
    if not (candidate.is_dir() or _is_regular_stat(stat)):
        raise HashingError(f"tree root is not a file or directory: {candidate}")
    return candidate.resolve()


def tree_manifest(path: str | Path) -> list[dict[str, Any]]:
    """Return a deterministic manifest for a file or directory tree.

    Directory entries are included so an empty directory and a missing
    directory cannot accidentally share a digest.  Paths are always POSIX
    relative names; a single file uses its basename as the relative name.
    Symlinks, sockets, devices, and other special files are rejected.  A
    symlink encountered below a directory is rejected even if it points back
    inside the tree.
    """

    root = _safe_tree_root(path)
    try:
        root_stat = root.lstat()
    except OSError as exc:  # pragma: no cover - root was checked above
        raise HashingError(f"cannot stat tree {root}: {exc}") from exc

    if _is_regular_stat(root_stat):
        return [
            {
                "path": root.name,
                "kind": "file",
                "size": root_stat.st_size,
                "sha256": sha256_file(root),
            }
        ]

    entries: list[dict[str, Any]] = []

    def visit(directory: Path, relative: PurePosixPath) -> None:
        try:
            with os.scandir(directory) as scanner:
                children = sorted(scanner, key=lambda item: item.name)
        except OSError as exc:
            raise HashingError(f"cannot enumerate tree {directory}: {exc}") from exc
        for item in children:
                # lstat is essential: Path.is_dir() follows links.
                try:
                    stat = item.stat(follow_symlinks=False)
                except OSError as exc:
                    raise HashingError(f"cannot stat tree entry {item.path}: {exc}") from exc
                item_relative = relative / item.name
                relative_text = item_relative.as_posix()
                if _is_symlink_stat(stat):
                    raise HashingError(f"refusing to hash symlink: {item.path}")
                if (stat.st_mode & 0o170000) == 0o040000:
                    entries.append({"path": relative_text, "kind": "directory"})
                    visit(Path(item.path), item_relative)
                elif _is_regular_stat(stat):
                    entries.append(
                        {
                            "path": relative_text,
                            "kind": "file",
                            "size": stat.st_size,
                            "sha256": sha256_file(Path(item.path)),
                        }
                    )
                else:
                    raise HashingError(f"refusing to hash special file: {item.path}")

    visit(root, PurePosixPath("."))
    # os.scandir traversal is already sorted, but sorting the final list also
    # makes this invariant explicit and protects future traversal changes.
    return sorted(entries, key=lambda entry: (entry["path"], entry["kind"]))


def tree_sha256(path: str | Path) -> str:
    """Return a deterministic content digest for a file or directory tree."""

    return canonical_json_sha256(tree_manifest(path))


def hash_tree(path: str | Path) -> str:
    """Alias for :func:`tree_sha256`."""

    return tree_sha256(path)


def canonical_tree_sha256(path: str | Path) -> str:
    """Explicitly named alias used by the Alignment specification."""

    return tree_sha256(path)


def _read_regular_file_bytes(candidate: Path) -> bytes:
    """Read raw bytes of an already lstat-validated regular file."""

    try:
        return candidate.read_bytes()
    except OSError as exc:
        raise HashingError(f"cannot read file {candidate}: {exc}") from exc


def _resolve_trace_payload_path(root: Path, relative: str) -> Path:
    """Resolve a trace payload path inside ``root``, matching TracePackage."""

    try:
        return resolve_contained_path(root, relative, kind="trace payload path")
    except PathBoundaryError as exc:
        raise ValueError(f"payload path escapes trace package: {relative}") from exc


def _hash_quantization_payloads(
    root: Path, relative_payloads: Iterable[str]
) -> list[dict[str, Any]]:
    """Validate and hash live quantization payload files under ``root``."""

    payloads: set[str] = set()
    for relative in relative_payloads:
        candidate = root / relative
        # Reject internal symlinks too, before resolve erases them.
        _resolve_trace_payload_path(root, relative)
        for part in (candidate, *candidate.parents):
            if part == root:
                break
            if part.is_symlink() or getattr(part, "is_junction", lambda: False)():
                raise HashingError(f"refusing to hash linked quantization payload: {part}")
        payloads.add(relative)
    entries: list[dict[str, Any]] = []
    for relative in sorted(payloads):
        candidate = _resolve_trace_payload_path(root, relative)
        entries.append(
            {
                "path": relative,
                "kind": "file",
                "size": candidate.stat().st_size,
                "sha256": sha256_file(candidate),
            }
        )
    return entries


def trace_metadata_manifest(
    path: str | Path, *, package: TracePackage | None = None
) -> list[dict[str, Any]]:
    """Return the content manifest for Trace IR metadata files.

    Plain trace payloads are excluded; quantized traces additionally bind code
    and parameter payloads because these define numerical interpretation.
    Testcases remain independently linked by their full tree digest. Missing optional metadata files
    are not synthesized, but the two required IR files are required to exist.
    """

    root = _safe_tree_root(path)
    if not root.is_dir():
        raise HashingError(f"trace metadata root is not a directory: {root}")
    names = (
        "manifest.json",
        "graph.json",
        "modules.json",
        "sources.json",
        "regions.json",
        "storages.json",
    )
    entries: list[dict[str, Any]] = []
    manifest_bytes: bytes | None = None
    graph_bytes: bytes | None = None
    manifest_sha: str | None = None
    graph_sha: str | None = None
    for name in names:
        candidate = root / name
        try:
            stat = candidate.lstat()
        except FileNotFoundError as exc:
            if name in {"manifest.json", "graph.json"}:
                raise HashingError(f"missing required trace metadata file: {name}") from exc
            continue
        except OSError as exc:
            raise HashingError(f"cannot stat trace metadata {candidate}: {exc}") from exc
        if _is_symlink_stat(stat):
            raise HashingError(f"refusing to hash symlink trace metadata: {candidate}")
        if not _is_regular_stat(stat):
            raise HashingError(f"trace metadata is not a regular file: {candidate}")
        if name == "manifest.json":
            manifest_bytes = _read_regular_file_bytes(candidate)
            digest = hashlib.sha256(manifest_bytes).hexdigest()
            manifest_sha = digest
        elif name == "graph.json":
            graph_bytes = _read_regular_file_bytes(candidate)
            digest = hashlib.sha256(graph_bytes).hexdigest()
            graph_sha = digest
        else:
            digest = sha256_file(candidate)
        entries.append(
            {
                "path": name,
                "kind": "file",
                "size": stat.st_size,
                "sha256": digest,
            }
        )

    assert manifest_bytes is not None and graph_bytes is not None
    assert manifest_sha is not None and graph_sha is not None

    # Quantized graph semantics depend on code AND parameter bytes, even if
    # metadata is unchanged. Bind these before session reuse is considered.
    cached_digests = (
        getattr(package, "_metadata_validation_digests", None)
        if package is not None
        else None
    )
    if package is not None and cached_digests == (manifest_sha, graph_sha):
        closure = getattr(package, "_quantization_closure", None)
        if closure:
            relative_payloads: list[str] = []
            for value_id in (*closure.quantized_ids, *closure.parameter_ids):
                value = package.graph.value(value_id)
                if value.capture.mode == "full" and value.capture.payload:
                    relative_payloads.append(value.capture.payload)
            entries.extend(_hash_quantization_payloads(root, relative_payloads))
        return entries

    # Direct JSON inspection: validate format version and scan graph value
    # dicts without constructing full IR dataclasses or calling TracePackage.load.
    from inferref.ir.version import (
        FORMAT,
        FORMAT_VERSION,
        QUANTIZED_FORMAT_VERSION,
        check_format_version,
    )

    manifest_data = json.loads(manifest_bytes.decode("utf-8"))
    if not isinstance(manifest_data, Mapping):
        raise HashingError("trace manifest.json must be a JSON object")
    fmt = manifest_data.get("format", FORMAT)
    version = manifest_data.get("format_version", FORMAT_VERSION)
    check_format_version(fmt, version)

    if b"quantization" not in graph_bytes and b"\\u" not in graph_bytes:
        return entries

    graph_data = json.loads(graph_bytes.decode("utf-8"))
    if not isinstance(graph_data, Mapping):
        raise HashingError("trace graph.json must be a JSON object")
    raw_values = graph_data.get("values", ())
    if any(isinstance(record, Mapping) and "quantization" in record for record in raw_values):
        from inferref.quantization.artifacts import validate_registry
        from inferref.quantization.spec import QuantizationError

        if version != QUANTIZED_FORMAT_VERSION:
            raise QuantizationError(
                "embedded quantization requires trace format_version 1.0"
            )
        closure = validate_registry(raw_values)
        if closure:
            values_by_id = {record["id"]: record for record in raw_values}
            relative_payloads = []
            for value_id in (*closure.quantized_ids, *closure.parameter_ids):
                capture = values_by_id[value_id].get("capture")
                if (
                    isinstance(capture, Mapping)
                    and capture.get("mode") == "full"
                    and capture.get("payload")
                ):
                    relative_payloads.append(capture["payload"])
            entries.extend(_hash_quantization_payloads(root, relative_payloads))
    return entries


def trace_metadata_sha256(
    path: str | Path, *, package: TracePackage | None = None
) -> str:
    """Hash the graph/manifest metadata of one Trace IR package."""

    return canonical_json_sha256(trace_metadata_manifest(path, package=package))


def _adapter_public_record(adapter: Any) -> Mapping[str, Any]:
    """Get a validated/public adapter mapping without retaining secrets."""

    if isinstance(adapter, (str, Path)):
        source = Path(adapter)
        try:
            from inferref.agent.protocol import EngineAdapter

            return EngineAdapter.load(source).to_dict()
        except Exception:
            try:
                value = json.loads(source.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise HashingError(f"cannot read adapter definition {source}: {exc}") from exc
    elif hasattr(adapter, "to_dict") and callable(adapter.to_dict):
        value = adapter.to_dict()
    else:
        value = adapter
    if not isinstance(value, Mapping):
        raise HashingError("adapter definition must be a JSON object")
    return value


def normalize_adapter(adapter: Any) -> dict[str, Any]:
    """Return the redacted, normalized Adapter v0.2 definition.

    The adapter loader's ``to_dict`` already redacts environment values, but
    this function also accepts raw JSON so hashing can happen before the
    adapter object is constructed.  Unknown fields are intentionally ignored:
    they are not part of the executable Adapter ABI and may contain secrets.
    The source filename is likewise excluded because it is a reference, not a
    definition.
    """

    raw = _adapter_public_record(adapter)
    known = (
        "format",
        "format_version",
        "name",
        "command",
        "timeout_seconds",
        "cwd",
        "max_output_chars",
        "max_artifact_bytes",
        "max_artifact_files",
        "target_device",
        "capabilities",
        "binary_paths",
        "build",
    )
    normalized: dict[str, Any] = {
        key: raw[key]
        for key in known
        if key in raw and key != "source"
    }

    # Prefer keys from the raw environment map.  For an EngineAdapter object
    # only ``environment_keys`` is exposed by ``to_dict``.
    environment = raw.get("environment")
    if isinstance(environment, Mapping):
        if not all(isinstance(key, str) for key in environment):
            raise HashingError("adapter environment keys must be strings")
        environment_keys = sorted(environment)
    else:
        keys = raw.get("environment_keys", [])
        if keys is None:
            keys = []
        if not isinstance(keys, (list, tuple)) or not all(
            isinstance(key, str) for key in keys
        ):
            raise HashingError("adapter environment_keys must be a string array")
        environment_keys = sorted(set(keys))
    normalized["environment_keys"] = environment_keys

    # Normalise harmless JSON shape differences.  Do not coerce command
    # arguments or capability values: the adapter validator owns their exact
    # ABI semantics and a digest must change when they change.
    command = normalized.get("command")
    if isinstance(command, tuple):
        normalized["command"] = list(command)
    elif command is not None and not isinstance(command, list):
        raise HashingError("adapter command must be a string array")
    binary_paths = normalized.get("binary_paths")
    if isinstance(binary_paths, tuple):
        normalized["binary_paths"] = list(binary_paths)
    build = normalized.get("build")
    if isinstance(build, Mapping):
        build_copy = dict(build)
        if isinstance(build_copy.get("argv"), tuple):
            build_copy["argv"] = list(build_copy["argv"])
        build_copy.setdefault("cwd", None)
        build_copy.setdefault("timeout_s", 300.0)
        normalized["build"] = build_copy
    return normalized


def normalized_adapter_sha256(adapter: Any) -> str:
    """Hash the redacted normalized adapter definition."""

    return canonical_json_sha256(normalize_adapter(adapter))


def adapter_normalized_sha256(adapter: Any) -> str:
    """Alias for :func:`normalized_adapter_sha256`."""

    return normalized_adapter_sha256(adapter)


def hash_adapter(adapter: Any) -> str:
    """Alias used by callers that do not need to spell out normalization."""

    return normalized_adapter_sha256(adapter)


def _adapter_binary_context(adapter_or_mapping: Any) -> tuple[tuple[str, ...], Path]:
    """Return configured binary paths and the directory they resolve against."""

    if isinstance(adapter_or_mapping, (str, Path)):
        source = Path(adapter_or_mapping)
        try:
            from inferref.agent.protocol import EngineAdapter

            adapter = EngineAdapter.load(source)
        except Exception as exc:
            raise HashingError(f"cannot load adapter {source}: {exc}") from exc
        return adapter.binary_paths, adapter.working_directory()
    if hasattr(adapter_or_mapping, "binary_paths") and hasattr(
        adapter_or_mapping, "working_directory"
    ):
        raw_paths = adapter_or_mapping.binary_paths
        if isinstance(raw_paths, str) or not isinstance(raw_paths, (list, tuple)):
            raise HashingError("adapter binary_paths must be a string array")
        return tuple(raw_paths), Path(adapter_or_mapping.working_directory())
    raw = _adapter_public_record(adapter_or_mapping)
    raw_paths = raw.get("binary_paths", ())
    if isinstance(raw_paths, str) or not isinstance(raw_paths, (list, tuple)):
        raise HashingError("adapter binary_paths must be a string array")
    raw_source = raw.get("source")
    directory = (
        Path(raw_source).parent
        if isinstance(raw_source, str) and raw_source
        else Path.cwd()
    )
    configured_cwd = raw.get("cwd")
    if isinstance(configured_cwd, str):
        base = Path(configured_cwd)
        if not base.is_absolute():
            base = directory / base
    else:
        base = directory
    return tuple(raw_paths), base.resolve()


def _is_absolute_binary_path(configured: str) -> bool:
    posix_path = PurePosixPath(configured)
    windows_path = PureWindowsPath(configured)
    return (
        posix_path.is_absolute()
        or windows_path.is_absolute()
        or bool(windows_path.drive)
        or bool(windows_path.root)
    )


def _regular_binary_file_stat(candidate: Path, configured: str) -> tuple[Path, os.stat_result]:
    try:
        stat = candidate.lstat()
    except FileNotFoundError as exc:
        raise HashingError(f"binary path does not exist: {configured}") from exc
    except OSError as exc:
        raise HashingError(f"cannot stat binary path {configured}: {exc}") from exc
    if _is_symlink_stat(stat):
        raise HashingError(f"refusing to fingerprint symlink binary path: {configured}")
    if not _is_regular_stat(stat):
        raise HashingError(f"binary path is not a regular file: {configured}")
    try:
        return candidate.resolve(strict=True), stat
    except OSError as exc:
        raise HashingError(f"cannot resolve binary path {configured}: {exc}") from exc


def _regular_binary_file(candidate: Path, configured: str) -> Path:
    resolved, _ = _regular_binary_file_stat(candidate, configured)
    return resolved


def _binary_sample_digest(path: Path, size: int) -> str:
    """Hash a bounded content sample so same-tick rewrites invalidate the cache.

    Windows file timestamps are quantised to the system clock tick, so two
    same-size writes can share ``st_mtime_ns``. Reading a bounded sample keeps
    cache hits cheap while detecting changed content in that case.
    """

    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            if size <= _BINARY_HASH_SAMPLE_BYTES * 3:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            else:
                digest.update(stream.read(_BINARY_HASH_SAMPLE_BYTES))
                stream.seek(size // 2)
                digest.update(stream.read(_BINARY_HASH_SAMPLE_BYTES))
                stream.seek(max(0, size - _BINARY_HASH_SAMPLE_BYTES))
                digest.update(stream.read(_BINARY_HASH_SAMPLE_BYTES))
    except OSError as exc:
        raise HashingError(f"cannot read file {path}: {exc}") from exc
    return digest.hexdigest()


def _cached_binary_sha256(resolved: Path, stat: os.stat_result) -> str:
    sample = _binary_sample_digest(resolved, stat.st_size)
    key = (
        str(resolved),
        stat.st_mtime_ns,
        stat.st_size,
        stat.st_ino,
        sample,
    )
    with _BINARY_HASH_CACHE_LOCK:
        cached = _BINARY_HASH_CACHE.get(key)
        if cached is not None:
            _BINARY_HASH_CACHE.move_to_end(key)
            return cached
    digest = sha256_file(resolved)
    with _BINARY_HASH_CACHE_LOCK:
        _BINARY_HASH_CACHE[key] = digest
        _BINARY_HASH_CACHE.move_to_end(key)
        while len(_BINARY_HASH_CACHE) > _BINARY_HASH_CACHE_MAX_ENTRIES:
            _BINARY_HASH_CACHE.popitem(last=False)
    return digest


def _reject_symlink_parents(base: Path, configured: str) -> None:
    current = base
    for part in Path(configured).parts[:-1]:
        current = current / part
        try:
            stat = current.lstat()
        except FileNotFoundError as exc:
            raise HashingError(f"binary path does not exist: {configured}") from exc
        except OSError as exc:
            raise HashingError(f"cannot stat binary path {configured}: {exc}") from exc
        if _is_symlink_stat(stat):
            raise HashingError(
                f"refusing to fingerprint symlink in binary path: {configured}"
            )


def _hash_binary_path(base: Path, configured: str) -> tuple[str, str]:
    if _is_absolute_binary_path(configured):
        resolved, stat = _regular_binary_file_stat(Path(configured), configured)
    else:
        try:
            resolve_contained_path(base, configured, kind="binary path")
        except PathBoundaryError as exc:
            raise HashingError(str(exc)) from exc
        _reject_symlink_parents(base, configured)
        resolved, stat = _regular_binary_file_stat(base / configured, configured)
    try:
        relative = resolved.relative_to(base)
    except ValueError:
        normalized = resolved.as_posix()
    else:
        normalized = relative.as_posix()
    return normalized, _cached_binary_sha256(resolved, stat)


def binary_paths_fingerprint(adapter_or_mapping: Any) -> dict[str, Any]:
    """Return the deterministic composite fingerprint of adapter binary paths.

    Relative paths resolve against ``adapter.working_directory()`` and must
    remain inside it. Every entry must be an existing regular file; missing
    paths, directories, symlinks and escaping relative paths fail closed before
    any engine process can start. The returned mapping has ``fingerprint`` (the
    composite SHA-256 hex digest) and ``files`` (normalized path -> file
    SHA-256) keys.
    """

    paths, working_directory = _adapter_binary_context(adapter_or_mapping)
    if (
        not paths
        or not all(isinstance(item, str) and item for item in paths)
        or len(set(paths)) != len(paths)
    ):
        raise HashingError(
            "adapter binary_paths must be a non-empty unique string array"
        )
    base = working_directory.resolve()
    try:
        base_stat = base.lstat()
    except OSError as exc:
        raise HashingError(
            f"cannot stat adapter working directory {base}: {exc}"
        ) from exc
    if _is_symlink_stat(base_stat) or not base.is_dir():
        raise HashingError(f"adapter working directory is not a directory: {base}")
    files: dict[str, str] = {}
    for configured in paths:
        normalized, digest = _hash_binary_path(base, configured)
        if normalized in files:
            raise HashingError(
                f"duplicate binary path after normalization: {normalized}"
            )
        files[normalized] = digest
    ordered = sorted(files)
    manifest = {
        "format": BINARY_FINGERPRINT_FORMAT,
        "files": [
            {"path": path, "sha256": files[path]}
            for path in ordered
        ],
    }
    fingerprint = canonical_json_sha256(manifest)
    return {
        "fingerprint": fingerprint,
        "files": {path: files[path] for path in ordered},
    }


def hash_path(path: str | Path) -> str:
    """Hash a regular file or a directory tree."""

    candidate = Path(path)
    try:
        stat = candidate.lstat()
    except OSError as exc:
        raise HashingError(f"cannot stat path {candidate}: {exc}") from exc
    if _is_symlink_stat(stat):
        raise HashingError(f"refusing to hash symlink: {candidate}")
    if _is_regular_stat(stat):
        return sha256_file(candidate)
    if (stat.st_mode & 0o170000) == 0o040000:
        return tree_sha256(candidate)
    raise HashingError(f"path is not a regular file or directory: {candidate}")


__all__ = [
    "BINARY_FINGERPRINT_FORMAT",
    "HashingError",
    "adapter_normalized_sha256",
    "binary_paths_fingerprint",
    "canonical_json",
    "canonical_json_sha256",
    "canonical_sha256",
    "canonical_tree_sha256",
    "hash_adapter",
    "hash_json",
    "hash_path",
    "hash_tree",
    "normalize_adapter",
    "normalized_adapter_sha256",
    "sha256_bytes",
    "sha256_file",
    "trace_metadata_manifest",
    "trace_metadata_sha256",
    "tree_manifest",
    "tree_sha256",
]
