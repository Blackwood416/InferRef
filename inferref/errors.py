"""Shared base exception hierarchy for InferRef.

This module is pure stdlib so every core, IR, and optional frontend package can
inherit from :class:`InferRefError` without pulling in third-party dependencies.
"""

from __future__ import annotations


class InferRefError(Exception):
    """Base class for all InferRef library errors."""


__all__ = ["InferRefError"]
