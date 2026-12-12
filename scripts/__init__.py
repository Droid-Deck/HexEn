"""HexEn CLI scripts package.

Keeps top-level `scripts/` focused on the core HexEn public toolchain while transparently
retaining import resolution for historical research scripts archived under `scripts/archive/`.
"""
from __future__ import annotations

from pathlib import Path

_ARCHIVE = Path(__file__).resolve().parent / "archive"
if _ARCHIVE.is_dir() and str(_ARCHIVE) not in __path__:
    __path__.append(str(_ARCHIVE))
