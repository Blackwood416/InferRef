"""Allow running InferRef with ``python -m inferref``."""

from __future__ import annotations

from inferref.cli.main import main

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
