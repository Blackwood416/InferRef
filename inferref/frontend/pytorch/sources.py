"""Source mapping (IR §26, §27; SPEC §16, §58).

Runtime operators are mapped back to the Python source that issued them by
walking the interpreter stack and dropping frames belonging to PyTorch itself
and to InferRef. What remains is model code — for Hugging Face models that is
``modeling_*.py``, which is exactly the location an engine developer wants.

Records are deduplicated by stack signature: a model typically issues thousands
of operators from a few hundred distinct source locations.
"""

from __future__ import annotations

import linecache
import os
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path

from inferref.ir.source import SourceFrame, SourceRecord

#: Directories whose frames are never interesting as a source mapping.
_FRAMEWORK_ROOTS: tuple[str, ...] = ()


def _framework_roots() -> tuple[str, ...]:
    global _FRAMEWORK_ROOTS
    if _FRAMEWORK_ROOTS:
        return _FRAMEWORK_ROOTS
    roots: list[str] = []
    try:
        import torch

        roots.append(os.path.dirname(os.path.abspath(torch.__file__)))
    except Exception:  # pragma: no cover - torch always present in this frontend
        pass
    import inferref

    roots.append(os.path.dirname(os.path.abspath(inferref.__file__)))
    _FRAMEWORK_ROOTS = tuple(roots)
    return _FRAMEWORK_ROOTS


def _is_framework_frame(filename: str) -> bool:
    if not filename or filename.startswith("<"):
        return True
    absolute = os.path.abspath(filename)
    if any(absolute.startswith(root + os.sep) for root in _framework_roots()):
        return True
    # Import machinery and stdlib runpy noise.
    return "importlib" in absolute and "_bootstrap" in absolute


@dataclass
class SourceMapper:
    """Captures and deduplicates source mappings."""

    path_mode: str = "relative"
    embed_source_text: bool = False
    max_frames: int = 32
    base_dir: Path = field(default_factory=Path.cwd)

    _records: dict[tuple, SourceRecord] = field(default_factory=dict)
    _next_id: int = 1
    _framework_cache: dict[str, bool] = field(default_factory=dict, init=False, repr=False)
    _path_cache: dict[str, str] = field(default_factory=dict, init=False, repr=False)
    _raw_key_cache: dict[tuple[tuple[str, int, str], ...], int] = field(
        default_factory=dict, init=False, repr=False
    )

    def capture(self, skip: int = 0) -> int | None:
        """Capture the current model-level stack; returns a source record id.

        ``skip`` drops that many innermost frames before filtering, letting the
        caller exclude its own plumbing.
        """
        raw_frames: list[tuple[str, int, str]] = []
        framework_cache = self._framework_cache
        max_frames = self.max_frames

        getframe = getattr(sys, "_getframe", None)
        if getframe is not None:
            try:
                frame = getframe(skip)
            except ValueError:
                return None

            raw_append = raw_frames.append
            fw_get = framework_cache.get
            # Innermost first — the location a human reads is the deepest model frame.
            while frame is not None:
                code = frame.f_code
                filename = code.co_filename
                is_fw = fw_get(filename)
                if is_fw is None:
                    is_fw = _is_framework_frame(filename)
                    framework_cache[filename] = is_fw
                if not is_fw:
                    raw_append((filename, frame.f_lineno or 0, code.co_name))
                    if len(raw_frames) >= max_frames:
                        break
                frame = frame.f_back
            # Drop the live frame reference immediately so locals cannot be retained.
            frame = None
        else:
            raw: list[traceback.FrameSummary] = traceback.extract_stack()
            if skip:
                if skip < 0 or skip >= len(raw):
                    return None
                raw = raw[: len(raw) - skip]

            # Innermost first — the location a human reads is the deepest model frame.
            for summary in reversed(raw):
                filename = summary.filename
                is_fw = framework_cache.get(filename)
                if is_fw is None:
                    is_fw = _is_framework_frame(filename)
                    framework_cache[filename] = is_fw
                if not is_fw:
                    raw_frames.append((filename, summary.lineno or 0, summary.name))
                    if len(raw_frames) >= max_frames:
                        break

        if not raw_frames:
            return None

        raw_key = tuple(raw_frames)
        cached_id = self._raw_key_cache.get(raw_key)
        if cached_id is not None:
            return cached_id

        frames = tuple(
            SourceFrame(
                file=self._format_path(filename),
                line=lineno,
                function=func_name,
                source_text=self._source_text(filename, lineno),
            )
            for filename, lineno, func_name in raw_frames
        )

        key = tuple((f.file, f.line, f.function) for f in frames)
        existing = self._records.get(key)
        if existing is not None:
            self._raw_key_cache[raw_key] = existing.id
            return existing.id

        record = SourceRecord(id=self._next_id, primary=frames[0], stack=frames)
        self._next_id += 1
        self._records[key] = record
        self._raw_key_cache[raw_key] = record.id
        return record.id

    def _format_path(self, filename: str) -> str:
        cached = self._path_cache.get(filename)
        if cached is not None:
            return cached
        if self.path_mode == "redacted":
            formatted = os.path.basename(filename)
        else:
            absolute = os.path.abspath(filename)
            if self.path_mode == "absolute":
                formatted = absolute
            else:
                try:
                    formatted = os.path.relpath(absolute, self.base_dir).replace(os.sep, "/")
                except ValueError:
                    # Different drive on Windows — fall back to the absolute path.
                    formatted = absolute.replace(os.sep, "/")
        self._path_cache[filename] = formatted
        return formatted

    def _source_text(self, filename: str, lineno: int | None) -> str | None:
        if not self.embed_source_text or not lineno:
            return None
        text = linecache.getline(filename, lineno)
        return text.strip() or None

    def records(self) -> list[SourceRecord]:
        return sorted(self._records.values(), key=lambda r: r.id)


def python_version() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
