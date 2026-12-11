r"""Where the package keeps its data and caches.

The installed package may not be writable (e.g. in a shared conda
environment), so nothing is written next to the code. Data that is
downloaded once (the ENDF database) goes in the user's data folder, and
results that are only kept to save time (templates, broadening matrices)
go in the user's cache folder:

========  ========================================  ================================
          Windows                                   Linux (macOS: ~/Library/...)
========  ========================================  ================================
data      ``%LOCALAPPDATA%\nrti-analysis``          ``~/.local/share/nrti-analysis``
cache     ``%LOCALAPPDATA%\nrti-analysis\cache``    ``~/.cache/nrti-analysis``
========  ========================================  ================================

``NRTI_DATA_DIR`` and ``NRTI_CACHE_DIR`` move them (the XDG variables are
honoured on Linux too). The caches can be deleted at any time.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

__all__ = ["cache_dir", "data_dir"]

APP_NAME = "nrti-analysis"


def data_dir() -> Path:
    """The folder for data downloaded once and kept, such as the ENDF database."""
    override = os.environ.get("NRTI_DATA_DIR")
    if override:
        return Path(override).expanduser()
    if sys.platform == "win32":
        return _local_app_data() / APP_NAME
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME
    base = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(base) / APP_NAME


def cache_dir(name: str | None = None) -> Path:
    """The folder for a cache, which can be deleted at any time.

    Args:
        name: The cache within it (e.g. ``"templates"``), or None for the
            folder that holds them all.
    """
    override = os.environ.get("NRTI_CACHE_DIR")
    if override:
        base = Path(override).expanduser()
    elif sys.platform == "win32":
        base = _local_app_data() / APP_NAME / "cache"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches" / APP_NAME
    else:
        xdg = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
        base = Path(xdg) / APP_NAME
    return base if name is None else base / name


def _local_app_data() -> Path:
    local = os.environ.get("LOCALAPPDATA")
    return Path(local) if local else Path.home() / "AppData" / "Local"
