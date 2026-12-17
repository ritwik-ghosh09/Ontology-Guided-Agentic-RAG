"""Where the chat server keeps its state files.

By default they are in the repository. Set CHAT_STATE_DIR to
keep them in another folder (the Docker image uses a volume).
"""

from __future__ import annotations

import os
from pathlib import Path

ENV_VAR = "CHAT_STATE_DIR"


def state_path(default: Path) -> Path:
    """``default``, or its file name inside ``$CHAT_STATE_DIR`` when set."""
    root = os.getenv(ENV_VAR, "").strip()
    if not root:
        return default
    directory = Path(root)
    directory.mkdir(parents=True, exist_ok=True)
    return directory / default.name
