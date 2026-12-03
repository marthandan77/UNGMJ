"""Storage roots shared by local, GitHub Actions, and Hugging Face runs."""
from __future__ import annotations

import os
from pathlib import Path


def storage_root() -> Path:
    """Return the durable project root when configured, local data otherwise."""
    value = os.getenv("UNGMJ_STORAGE_ROOT", "").strip()
    return Path(value).expanduser() if value else Path("data")


def ledger_root() -> Path:
    return storage_root() / "ledger"
