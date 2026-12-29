"""Frontend adapters: framework execution -> InferRef Trace IR (SPEC §6)."""

from __future__ import annotations

from inferref.errors import InferRefError


class HierarchicalTraceError(InferRefError, ValueError):
    """Raised when a hierarchical step trace cannot be compiled as requested."""


__all__ = ["HierarchicalTraceError"]

