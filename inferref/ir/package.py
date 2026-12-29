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
from collections.abc import Mapping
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
    _module_index_cache: dict[int, ModuleRecord] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _module_index_stamp: tuple[list[ModuleRecord], int] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _source_index_cache: dict[int, SourceRecord] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _source_index_stamp: tuple[list[SourceRecord], int] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _region_id_index_cache: dict[int, RegionRecord] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _region_name_index_cache: dict[str, RegionRecord] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _region_index_stamp: tuple[list[RegionRecord], int] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _regions_by_op_cache: dict[int, tuple[RegionRecord, ...]] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _innermost_region_by_op_cache: dict[int, RegionRecord] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _region_op_index_stamp: tuple[list[RegionRecord], int] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    # -- indexing ---------------------------------------------------------

    def _invalidate_region_indices(self) -> None:
        """Clear lazily constructed region lookup and operator-to-region caches."""
        self._region_id_index_cache = None
        self._region_name_index_cache = None
        self._region_index_stamp = None
        self._regions_by_op_cache = None
        self._innermost_region_by_op_cache = None
        self._region_op_index_stamp = None

    def _invalidate_lazy_indices(self) -> None:
        """Clear all lazily constructed metadata and region lookup caches."""
        self._module_index_cache = None
        self._module_index_stamp = None
        self._source_index_cache = None
        self._source_index_stamp = None
        self._invalidate_region_indices()

    def _invalidate_region_index(self) -> None:
        self._invalidate_region_indices()

    def reindex(self) -> None:
        """Invalidate lazy lookup tables after mutating record lists or records."""
        self._invalidate_lazy_indices()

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

    def _ensure_module_index(self) -> dict[int, ModuleRecord]:
        stamp = self._module_index_stamp
        if (
            self._module_index_cache is not None
            and stamp is not None
            and stamp[0] is self.modules
            and stamp[1] == len(self.modules)
        ):
            return self._module_index_cache
        index: dict[int, ModuleRecord] = {}
        for m in self.modules:
            index.setdefault(m.id, m)
        self._module_index_cache = index
        self._module_index_stamp = (self.modules, len(self.modules))
        return index

    def _ensure_source_index(self) -> dict[int, SourceRecord]:
        stamp = self._source_index_stamp
        if (
            self._source_index_cache is not None
            and stamp is not None
            and stamp[0] is self.sources
            and stamp[1] == len(self.sources)
        ):
            return self._source_index_cache
        index: dict[int, SourceRecord] = {}
        for s in self.sources:
            index.setdefault(s.id, s)
        self._source_index_cache = index
        self._source_index_stamp = (self.sources, len(self.sources))
        return index

    def _ensure_region_index(
        self,
    ) -> tuple[dict[int, RegionRecord], dict[str, RegionRecord]]:
        stamp = self._region_index_stamp
        if (
            self._region_id_index_cache is not None
            and self._region_name_index_cache is not None
            and stamp is not None
            and stamp[0] is self.regions
            and stamp[1] == len(self.regions)
        ):
            return self._region_id_index_cache, self._region_name_index_cache
        by_id: dict[int, RegionRecord] = {}
        by_name: dict[str, RegionRecord] = {}
        for r in self.regions:
            by_id.setdefault(r.id, r)
            by_name.setdefault(r.name, r)
        self._region_id_index_cache = by_id
        self._region_name_index_cache = by_name
        self._region_index_stamp = (self.regions, len(self.regions))
        return by_id, by_name

    def _ensure_region_op_index(
        self,
    ) -> tuple[dict[int, tuple[RegionRecord, ...]], dict[int, RegionRecord]]:
        stamp = self._region_op_index_stamp
        if (
            self._regions_by_op_cache is not None
            and self._innermost_region_by_op_cache is not None
            and stamp is not None
            and stamp[0] is self.regions
            and stamp[1] == len(self.regions)
        ):
            return self._regions_by_op_cache, self._innermost_region_by_op_cache
        by_op_lists: dict[int, list[RegionRecord]] = {}
        innermost_by_op: dict[int, RegionRecord] = {}
        for r in self.regions:
            region_size = len(r.node_ids)
            for op_id in dict.fromkeys(r.node_ids):
                by_op_lists.setdefault(op_id, []).append(r)
                current = innermost_by_op.get(op_id)
                if current is None or region_size < len(current.node_ids):
                    innermost_by_op[op_id] = r
        by_op = {op_id: tuple(regs) for op_id, regs in by_op_lists.items()}
        self._regions_by_op_cache = by_op
        self._innermost_region_by_op_cache = innermost_by_op
        self._region_op_index_stamp = (self.regions, len(self.regions))
        return by_op, innermost_by_op

    # -- lookup -----------------------------------------------------------

    def module(self, module_id: int) -> ModuleRecord | None:
        return self._ensure_module_index().get(module_id)

    def source(self, source_id: int | None) -> SourceRecord | None:
        if source_id is None:
            return None
        return self._ensure_source_index().get(source_id)

    def region(self, name_or_id: str | int) -> RegionRecord | None:
        by_id, by_name = self._ensure_region_index()
        if isinstance(name_or_id, str):
            found = by_name.get(name_or_id)
            if found is not None:
                return found
            if name_or_id.isdigit():
                return by_id.get(int(name_or_id))
            return None
        return by_id.get(name_or_id)

    def regions_for_op(self, op_id: int) -> tuple[RegionRecord, ...]:
        """Regions containing ``op_id``, preserving ``self.regions`` order."""
        return self._ensure_region_op_index()[0].get(op_id, ())

    def innermost_region_for_op(self, op_id: int) -> RegionRecord | None:
        """Smallest region containing ``op_id`` (ties break by ``self.regions`` order)."""
        return self._ensure_region_op_index()[1].get(op_id)

    def smallest_region_for_op(self, op_id: int) -> str | None:
        """Return the name of the smallest region containing ``op_id``, or None."""
        region = self.innermost_region_for_op(op_id)
        return region.name if region is not None else None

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
            raw = _read_json(path)
            if not isinstance(raw, Mapping):
                raise ValueError(
                    f"{name} must be a JSON object, got {type(raw).__name__}"
                )
            items = raw.get(key, ())
            if not isinstance(items, (list, tuple)):
                raise ValueError(
                    f"{name} field {key!r} must be a list, got {type(items).__name__}"
                )
            return [record_cls.from_dict(d) for d in items]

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
