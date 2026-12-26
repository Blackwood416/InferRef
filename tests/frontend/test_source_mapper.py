"""Unit and regression tests for SourceMapper frame walking and caching."""

from __future__ import annotations

import gc
import importlib.util
import linecache
import os
import sys
import time
import traceback
import types
import weakref
from pathlib import Path

import pytest

from inferref.frontend.pytorch.sources import SourceMapper, _is_framework_frame
from inferref.ir.source import SourceFrame, SourceRecord


class _BaselineSourceMapper:
    """Reference implementation matching the pre-optimization traceback.extract_stack path."""

    def __init__(
        self,
        *,
        path_mode: str = "relative",
        embed_source_text: bool = False,
        max_frames: int = 32,
        base_dir: Path | None = None,
    ) -> None:
        self.path_mode = path_mode
        self.embed_source_text = embed_source_text
        self.max_frames = max_frames
        self.base_dir = base_dir if base_dir is not None else Path.cwd()
        self._records: dict[tuple, SourceRecord] = {}
        self._next_id = 1

    def capture(self, skip: int = 0) -> int | None:
        raw = traceback.extract_stack()
        # SourceMapper.capture lives inside inferref/ (filtered as a framework frame),
        # whereas this test helper lives in tests/; drop this helper frame when skip=0
        # so both implementations start at the exact same caller frame.
        effective_skip = max(skip, 1)
        if effective_skip >= len(raw):
            return None
        raw = raw[: len(raw) - effective_skip]

        frames: list[SourceFrame] = []
        for summary in reversed(raw):
            if _is_framework_frame(summary.filename):
                continue
            frames.append(
                SourceFrame(
                    file=self._format_path(summary.filename),
                    line=summary.lineno or 0,
                    function=summary.name,
                    source_text=self._source_text(summary.filename, summary.lineno),
                )
            )
            if len(frames) >= self.max_frames:
                break

        if not frames:
            return None

        key = tuple((f.file, f.line, f.function) for f in frames)
        existing = self._records.get(key)
        if existing is not None:
            return existing.id

        record = SourceRecord(id=self._next_id, primary=frames[0], stack=tuple(frames))
        self._next_id += 1
        self._records[key] = record
        return record.id

    def _format_path(self, filename: str) -> str:
        if self.path_mode == "redacted":
            return os.path.basename(filename)
        absolute = os.path.abspath(filename)
        if self.path_mode == "absolute":
            return absolute
        try:
            return os.path.relpath(absolute, self.base_dir).replace(os.sep, "/")
        except ValueError:
            return absolute.replace(os.sep, "/")

    def _source_text(self, filename: str, lineno: int | None) -> str | None:
        if not self.embed_source_text or not lineno:
            return None
        text = linecache.getline(filename, lineno)
        return text.strip() or None

    def records(self) -> list[SourceRecord]:
        return sorted(self._records.values(), key=lambda r: r.id)


def _capture_at_depth(mappers: list, depth: int, skip: int) -> list[int | None]:
    if depth > 0:
        return _capture_at_depth(mappers, depth - 1, skip)
    # Invoke every mapper from the exact same line so line numbers match identically.
    return [mapper.capture(skip=skip) for mapper in mappers]


@pytest.mark.parametrize("path_mode", ["relative", "absolute", "redacted"])
@pytest.mark.parametrize("embed_source_text", [False, True])
@pytest.mark.parametrize(
    ("depth", "max_frames", "skip"),
    [
        (0, 32, 0),
        (2, 32, 1),
        (4, 32, 2),
        (12, 5, 1),  # deeper than max_frames
        (2, 32, 10_000),  # out-of-range skip
    ],
)
def test_exact_equivalence_with_baseline(
    path_mode: str,
    embed_source_text: bool,
    depth: int,
    max_frames: int,
    skip: int,
) -> None:
    base_dir = Path.cwd()
    fast = SourceMapper(
        path_mode=path_mode,
        embed_source_text=embed_source_text,
        max_frames=max_frames,
        base_dir=base_dir,
    )
    baseline = _BaselineSourceMapper(
        path_mode=path_mode,
        embed_source_text=embed_source_text,
        max_frames=max_frames,
        base_dir=base_dir,
    )

    # First call (cold cache) and second call (warm cache) must both match baseline.
    for _ in range(2):
        fast_id, base_id = _capture_at_depth([fast, baseline], depth=depth, skip=skip)
        assert fast_id == base_id

    assert fast.records() == baseline.records()


def test_out_of_range_skip_returns_none() -> None:
    mapper = SourceMapper()
    assert mapper.capture(skip=10_000) is None
    assert mapper.records() == []


def test_redacted_mode_deduplicates_distinct_files_with_same_basename(
    tmp_path: Path,
) -> None:
    code = (
        "def run(mapper):\n"
        "    return mapper.capture(skip=1)\n"
    )
    dir_a = tmp_path / "pkg_a"
    dir_b = tmp_path / "pkg_b"
    dir_a.mkdir()
    dir_b.mkdir()
    file_a = dir_a / "shared_model.py"
    file_b = dir_b / "shared_model.py"
    file_a.write_text(code, encoding="utf-8")
    file_b.write_text(code, encoding="utf-8")

    def _load(name: str, path: Path):
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    mod_a = _load("_inferref_test_redacted_a", file_a)
    mod_b = _load("_inferref_test_redacted_b", file_b)

    mapper = SourceMapper(path_mode="redacted", embed_source_text=True)
    # Call both modules from the exact same wrapper line so caller frames match.
    ids = [mod.run(mapper) for mod in (mod_a, mod_b, mod_b)]

    assert ids[0] is not None
    assert ids == [ids[0], ids[0], ids[0]]
    assert len(mapper.records()) == 1
    assert mapper.records()[0].primary is not None
    assert mapper.records()[0].primary.file == "shared_model.py"
    # Both distinct raw stack keys should now be cached to the same record id.
    assert len(mapper._raw_key_cache) == 2


def test_repeated_captures_skip_path_normalization_and_linecache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mapper = SourceMapper(path_mode="relative", embed_source_text=True)

    def _site_a() -> int | None:
        return mapper.capture(skip=1)

    def _site_b() -> int | None:
        return mapper.capture(skip=1)

    counts = {"abspath": 0, "relpath": 0, "getline": 0}
    real_abspath = os.path.abspath
    real_relpath = os.path.relpath
    real_getline = linecache.getline

    def _spy_abspath(p):
        counts["abspath"] += 1
        return real_abspath(p)

    def _spy_relpath(p, start=os.curdir):
        counts["relpath"] += 1
        return real_relpath(p, start)

    def _spy_getline(filename, lineno, module_globals=None):
        counts["getline"] += 1
        return real_getline(filename, lineno, module_globals)

    # First iteration warms up the call site; subsequent iterations from the
    # exact same line must hit _raw_key_cache with zero abspath/relpath/getline calls.
    first_id: int | None = None
    for i in range(11):
        captured = _site_a()
        if i == 0:
            first_id = captured
            assert first_id is not None
            monkeypatch.setattr(os.path, "abspath", _spy_abspath)
            monkeypatch.setattr(os.path, "relpath", _spy_relpath)
            monkeypatch.setattr(linecache, "getline", _spy_getline)
        else:
            assert captured == first_id
    assert counts == {"abspath": 0, "relpath": 0, "getline": 0}

    # A new call site in the same file misses _raw_key_cache, but still hits
    # _framework_cache and _path_cache so abspath/relpath remain 0.
    second_id: int | None = None
    for i in range(2):
        captured = _site_b()
        if i == 0:
            second_id = captured
            assert second_id is not None
            assert second_id != first_id
            assert counts["abspath"] == 0
            assert counts["relpath"] == 0
            assert counts["getline"] > 0
            counts["getline"] = 0
        else:
            assert captured == second_id
            assert counts == {"abspath": 0, "relpath": 0, "getline": 0}


def test_caches_are_scoped_per_mapper_instance(tmp_path: Path) -> None:
    mapper_rel = SourceMapper(path_mode="relative", base_dir=tmp_path)
    mapper_abs = SourceMapper(path_mode="absolute", base_dir=tmp_path)
    mapper_red = SourceMapper(path_mode="redacted", base_dir=tmp_path)

    rel_id, abs_id, red_id = _capture_at_depth(
        [mapper_rel, mapper_abs, mapper_red], depth=1, skip=1
    )
    assert rel_id == 1 and abs_id == 1 and red_id == 1

    rel_file = mapper_rel.records()[0].primary.file
    abs_file = mapper_abs.records()[0].primary.file
    red_file = mapper_red.records()[0].primary.file

    assert abs_file == os.path.abspath(__file__)
    assert red_file == os.path.basename(__file__)
    try:
        expected_rel = os.path.relpath(os.path.abspath(__file__), tmp_path).replace(
            os.sep, "/"
        )
    except ValueError:
        # Different drive on Windows — SourceMapper falls back to the absolute path.
        expected_rel = os.path.abspath(__file__).replace(os.sep, "/")
    assert rel_file == expected_rel


def test_mapper_does_not_retain_frame_references() -> None:
    class _LocalPayload:
        pass

    mapper = SourceMapper()

    def _capture_with_local() -> weakref.ref[_LocalPayload]:
        payload = _LocalPayload()
        ref = weakref.ref(payload)
        source_id = mapper.capture(skip=0)
        assert source_id is not None
        return ref

    payload_ref = _capture_with_local()
    gc.collect()
    assert payload_ref() is None, "SourceMapper retained a frame holding local objects"

    # Also verify no live FrameType is reachable anywhere inside mapper's state.
    visited: set[int] = set()
    stack: list[object] = [mapper.__dict__]
    while stack:
        obj = stack.pop()
        obj_id = id(obj)
        if obj_id in visited:
            continue
        visited.add(obj_id)
        assert not isinstance(obj, types.FrameType)
        if isinstance(obj, dict):
            stack.extend(obj.keys())
            stack.extend(obj.values())
        elif isinstance(obj, (list, tuple, set)):
            stack.extend(obj)


def test_fallback_when_sys_getframe_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fast = SourceMapper(path_mode="relative", embed_source_text=True)

    captured_stack: list[traceback.StackSummary] = []

    class _StackSniffer:
        def capture(self, skip: int = 1) -> int | None:
            captured_stack.append(traceback.extract_stack())
            return None

    sniffer = _StackSniffer()
    results = [obj.capture(skip=1) for obj in (sniffer, fast)]
    fast_id = results[1]
    assert fast_id is not None
    sample_stack = captured_stack[0]

    monkeypatch.setattr(sys, "_getframe", None)
    monkeypatch.setattr(traceback, "extract_stack", lambda: sample_stack)

    fallback = SourceMapper(path_mode="relative", embed_source_text=True)
    fb_id = fallback.capture(skip=1)
    assert fb_id == fast_id
    assert fallback.records() == fast.records()

    # Out-of-range skip also returns None on the fallback path.
    assert fallback.capture(skip=len(sample_stack) + 5) is None

    # Verify fallback path still uses framework/path/raw-key caches on repeat calls.
    calls = {"abspath": 0, "relpath": 0}
    real_abspath = os.path.abspath
    real_relpath = os.path.relpath

    monkeypatch.setattr(
        os.path,
        "abspath",
        lambda p: (calls.__setitem__("abspath", calls["abspath"] + 1) or real_abspath(p)),
    )
    monkeypatch.setattr(
        os.path,
        "relpath",
        lambda p, s=os.curdir: (
            calls.__setitem__("relpath", calls["relpath"] + 1) or real_relpath(p, s)
        ),
    )

    assert fallback.capture(skip=1) == fb_id
    assert calls == {"abspath": 0, "relpath": 0}


def test_capture_benchmark_significantly_faster_than_baseline() -> None:
    depth = 25
    calls = 1_000

    fast = SourceMapper()
    baseline = _BaselineSourceMapper()

    def _leaf(mapper, i: int) -> int | None:
        k = i % 4
        if k == 0:
            return mapper.capture(skip=1)
        if k == 1:
            return mapper.capture(skip=1)
        if k == 2:
            return mapper.capture(skip=1)
        return mapper.capture(skip=1)

    def _recurse(mapper, d: int, i: int) -> int | None:
        if d <= 0:
            return _leaf(mapper, i)
        return _recurse(mapper, d - 1, i)

    # Warm up both mappers.
    for i in range(4):
        _recurse(fast, depth, i)
        _recurse(baseline, depth, i)

    t0 = time.perf_counter()
    for i in range(calls):
        _recurse(fast, depth, i)
    fast_elapsed = time.perf_counter() - t0

    t1 = time.perf_counter()
    for i in range(calls):
        _recurse(baseline, depth, i)
    baseline_elapsed = time.perf_counter() - t1

    speedup = baseline_elapsed / fast_elapsed
    # Windows CI runs with a slower interpreter/AV stack; keep a reduced but
    # still meaningful speedup floor there.
    minimum_speedup = 1.5 if sys.platform == "win32" else 5.0
    assert speedup >= minimum_speedup, (
        f"Expected SourceMapper.capture to be >={minimum_speedup:g}x faster than baseline at depth={depth}, "
        f"got {speedup:.2f}x (fast={fast_elapsed * 1e6 / calls:.2f} us/call, "
        f"baseline={baseline_elapsed * 1e6 / calls:.2f} us/call)"
    )
