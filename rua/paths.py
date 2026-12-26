"""The single default location for local RUA data. No I/O at import time."""

import os
from pathlib import Path


def data_dir() -> Path:
    override = os.environ.get("RUA_DATA_DIR")
    return Path(override).expanduser() if override else Path.home() / ".cache" / "rua"
