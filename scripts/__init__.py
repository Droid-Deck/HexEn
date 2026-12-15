"""HexEn CLI. Private archived experiments require an explicit developer opt-in."""
import os
from pathlib import Path

if os.environ.get("HEXEN_ENABLE_RESEARCH_ARCHIVE") == "1":
    _archive = Path(__file__).resolve().parent / "archive"
    if _archive.is_dir():
        __path__.append(str(_archive))
