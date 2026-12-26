"""Trace package directory I/O (IR §4; SPEC §38).

::

    example.irtrace/
    ├── manifest.json
    ├── graph.json
    ├── modules.json
    ├── sources.json
    ├── regions.json
    ├── storages.json
    ├── tensors/
    │   └── v00000194.irtensor
    └── reports/

This module is pure stdlib: loading a trace never requires PyTorch or numpy.
Reading tensor *payloads* requires numpy, but that lives in
:mod:`inferref.tensor.codec` and is only imported on demand.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from inferref.quantization.dependencies import DependencyClosure

from inferref.ir.graph import Graph
from inferref.ir.manifest import Manifest
from inferref.ir.module import ModuleRecord
from inferref.ir.paths import PathBoundaryError, resolve_contained_path
from inferref.ir.region import RegionRecord
from inferref.ir.source import SourceRecord
from inferref.ir.storage import StorageRecord

MANIFEST_FILE = "manifest.json"
GRAPH_FILE = "graph.json"
MODULES_FILE = "modules.json"
SOURCES_FILE = "sources.json"
REGIONS_FILE = "regions.json"
STORAGES_FILE = "storages.json"
TENSORS_DIR = "tensors"
REPORTS_DIR = "reports"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # sort_keys=False preserves our declared field order; indent keeps traces
    # human-inspectable (SPEC §8) and diffable in review.
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass
class TracePackage:
    """An on-disk (or in-memory) InferRef trace package."""

    manifest: Manifest = field(default_factory=Manifest)
    graph: Graph = field(default_factory=Graph)
    modules: list[ModuleRecord] = field(default_factory=list)
    sources: list[SourceRecord] = field(default_factory=list)
    regions: list[RegionRecord] = field(default_factory=list)
    storages: list[StorageRecord] = field(default_factory=list)

    #: Directory this package was loaded from, if any.
    root: Path | None = None

    #: Cached SHA-256 digests of ``(manifest.json, graph.json)`` and the
    #: corresponding validated quantization closure from ``load`` / ``save``.
    _metadata_validation_digests: tuple[str, str] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _quantization_closure: DependencyClosure | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _metadata_validation_stamp: (
        tuple[str, str, list[Any], int, tuple[str, str] | None] | None
    ) = field(default=None, init=False, repr=False, compare=False)
    _op_smallest_region_cache: dict[int, str] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _op_smallest_region_stamp: tuple[list[RegionRecord], int] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def _has_valid_metadata_cache(self) -> bool:
        stamp = self._metadata_validation_stamp
        if stamp is None:
            return False
        return (
            stamp[0] == self.manifest.format
            and stamp[1] == self.manifest.format_version
            and stamp[2] is self.graph.values
            and stamp[3] == len(self.graph.values)
            and stamp[4] == self._metadata_validation_digests
        )

    def _record_metadata_validation(self, closure: DependencyClosure | None) -> None:
        self._quantization_closure = closure
        self._metadata_validation_stamp = (
            self.manifest.format,
            self.manifest.format_version,
            self.graph.values,
            len(self.graph.values),
            self._metadata_validation_digests,
        )

    def _invalidate_region_index(self) -> None:
        self._op_smallest_region_cache = None
        self._op_smallest_region_stamp = None

    def _ensure_op_smallest_region_index(self) -> dict[int, str]:
        stamp = self._op_smallest_region_stamp
        if (
            self._op_smallest_region_cache is not None
            and stamp is not None
            and stamp[0] is self.regions
            and stamp[1] == len(self.regions)
        ):
            return self._op_smallest_region_cache
        smallest_size: dict[int, int] = {}
        smallest_name: dict[int, str] = {}
        for region in self.regions:
            size = len(region.node_ids)
            for op_id in region.node_ids:
                prev_size = smallest_size.get(op_id)
                if prev_size is None or size < prev_size:
                    smallest_size[op_id] = size
                    smallest_name[op_id] = region.name
        self._op_smallest_region_cache = smallest_name
        self._op_smallest_region_stamp = (self.regions, len(self.regions))
        return smallest_name

    def smallest_region_for_op(self, op_id: int) -> str | None:
        """Return the name of the smallest region containing ``op_id``, or None."""
        return self._ensure_op_smallest_region_index().get(op_id)

    # -- lookup -----------------------------------------------------------

    def module(self, module_id: int) -> ModuleRecord | None:
        for m in self.modules:
            if m.id == module_id:
                return m
        return None

    def source(self, source_id: int | None) -> SourceRecord | None:
        if source_id is None:
            return None
        for s in self.sources:
            if s.id == source_id:
                return s
        return None

    def region(self, name_or_id: str | int) -> RegionRecord | None:
        for r in self.regions:
            if r.id == name_or_id or r.name == name_or_id:
                return r
        if isinstance(name_or_id, str) and name_or_id.isdigit():
            return self.region(int(name_or_id))
        return None

    def module_path(self, op_module_stack: tuple[int, ...]) -> str:
        """Full module path for an operator's module stack (innermost wins)."""
        if not op_module_stack:
            return ""
        innermost = self.module(op_module_stack[-1])
        return innermost.path if innermost else ""

    def tensor_payload_path(self, relative: str) -> Path:
        """Resolve a payload path without allowing it to escape the package."""
        if self.root is None:
            raise ValueError("trace package has no root directory; cannot resolve payload")
        try:
            return resolve_contained_path(
                self.root, relative, kind="trace payload path"
            )
        except PathBoundaryError as exc:
            raise ValueError(
                f"payload path escapes trace package: {relative}"
            ) from exc

    # -- I/O --------------------------------------------------------------

    def save(self, root: str | Path) -> Path:
        """Write the package to ``root`` (creating it if needed)."""
        from inferref.quantization.artifacts import validate_trace_metadata

        closure = validate_trace_metadata(self)
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        root = root.resolve()
        if self.root is not None and self.root.resolve() != root.resolve():
            copied: set[str] = set()
            for value in self.graph.values:
                payload = value.capture.payload
                if value.capture.mode != "full" or not payload or payload in copied:
                    continue
                source = self.tensor_payload_path(payload)
                if not source.is_file():
                    continue
                destination = resolve_contained_path(
                    root, payload, kind="trace payload path"
                )
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
                copied.add(payload)
        manifest_path = _metadata_path(root, MANIFEST_FILE)
        graph_path = _metadata_path(root, GRAPH_FILE)
        _write_json(manifest_path, self.manifest.to_dict())
        _write_json(graph_path, self.graph.to_dict())
        _write_json(
            _metadata_path(root, MODULES_FILE),
            {"modules": [m.to_dict() for m in self.modules]},
        )
        _write_json(
            _metadata_path(root, SOURCES_FILE),
            {"sources": [s.to_dict() for s in self.sources]},
        )
        _write_json(
            _metadata_path(root, REGIONS_FILE),
            {"regions": [r.to_dict() for r in self.regions]},
        )
        _write_json(
            _metadata_path(root, STORAGES_FILE),
            {"storages": [s.to_dict() for s in self.storages]},
        )
        (root / TENSORS_DIR).mkdir(exist_ok=True)
        self.root = root
        self._metadata_validation_digests = (
            hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            hashlib.sha256(graph_path.read_bytes()).hexdigest(),
        )
        self._record_metadata_validation(closure)
        return root

    def save_regions(self) -> None:
        """Rewrite only ``regions.json`` (used by ``inferref region create``)."""
        if self.root is None:
            raise ValueError("trace package has no root directory")
        self._invalidate_region_index()
        _write_json(
            _metadata_path(self.root, REGIONS_FILE),
            {"regions": [r.to_dict() for r in self.regions]},
        )

    @classmethod
    def load(cls, root: str | Path) -> TracePackage:
        """Load a trace package from ``root``.

        Only ``manifest.json`` and ``graph.json`` are required (IR §47); the
        remaining files are optional and default to empty.
        """
        root = Path(root).resolve()
        if not root.is_dir():
            raise NotADirectoryError(f"not a trace package directory: {root}")

        manifest_path = _metadata_path(root, MANIFEST_FILE)
        if not manifest_path.is_file():
            raise FileNotFoundError(f"missing {MANIFEST_FILE} in {root}")
        manifest_bytes = manifest_path.read_bytes()
        manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
        manifest = Manifest.from_dict(json.loads(manifest_bytes.decode("utf-8")))

        graph_path = _metadata_path(root, GRAPH_FILE)
        if not graph_path.is_file():
            raise FileNotFoundError(f"missing {GRAPH_FILE} in {root}")
        graph_bytes = graph_path.read_bytes()
        graph_sha = hashlib.sha256(graph_bytes).hexdigest()
        graph = Graph.from_dict(json.loads(graph_bytes.decode("utf-8")))

        def _optional(name: str, key: str, record_cls: Any) -> list[Any]:
            path = _metadata_path(root, name)
            if not path.is_file():
                return []
            return [record_cls.from_dict(d) for d in _read_json(path).get(key, ())]

        package = cls(
            manifest=manifest,
            graph=graph,
            modules=_optional(MODULES_FILE, "modules", ModuleRecord),
            sources=_optional(SOURCES_FILE, "sources", SourceRecord),
            regions=_optional(REGIONS_FILE, "regions", RegionRecord),
            storages=_optional(STORAGES_FILE, "storages", StorageRecord),
            root=root,
        )
        from inferref.quantization.artifacts import validate_trace_metadata

        package._metadata_validation_digests = (manifest_sha, graph_sha)
        package._quantization_closure = validate_trace_metadata(package)
        return package


def is_trace_package(path: str | Path) -> bool:
    """Cheap check for whether ``path`` looks like a trace package directory."""
    path = Path(path).resolve()
    if not path.is_dir():
        return False
    try:
        manifest = _metadata_path(path, MANIFEST_FILE)
        graph = _metadata_path(path, GRAPH_FILE)
    except PathBoundaryError:
        return False
    return manifest.is_file() and graph.is_file()


def _metadata_path(root: Path, name: str) -> Path:
    return resolve_contained_path(root, name, kind=f"trace metadata path {name!r}")
