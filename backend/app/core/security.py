"""Filename sanitisation and path-traversal protection."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path, PureWindowsPath

_SAFE = re.compile(r"[^A-Za-z0-9._ -]")
_RESERVED = {
    "con",
    "prn",
    "aux",
    "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}


def safe_filename(name: str | None, default: str = "document") -> str:
    """Return a display-safe filename: no path components, control chars or reserved names.

    The result is only ever used for display and download headers; stored files are named by
    server-generated ids, so this is defence in depth rather than the primary control.
    """
    name = (name or "").replace("\\", "/").split("/")[-1]
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    name = _SAFE.sub("_", name).strip(" .")
    name = re.sub(r"\.{2,}", ".", name)[:120]
    stem = name.rsplit(".", 1)[0].lower()
    if not name or stem in _RESERVED:
        return default
    return name


def resolve_within(root: Path, *parts: str) -> Path:
    """Join ``parts`` under ``root`` and refuse anything that escapes it (``..``, symlinks, abs)."""
    root = root.resolve()
    for part in parts:
        # Windows-style absolute paths or drive letters are refused on every platform.
        if "\\" in part or PureWindowsPath(part).drive:
            raise ValueError("Path escapes storage root")
    target = root.joinpath(*parts).resolve()
    if not target.is_relative_to(root):
        raise ValueError("Path escapes storage root")
    return target
