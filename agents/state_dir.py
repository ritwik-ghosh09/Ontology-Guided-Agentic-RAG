"""Where the chat server keeps its runtime state files.

The chat writes a few small files while it runs: the persisted model
selection (``.pipeline_model.json``), the model-probe results
(``.model_health.json``), the AcademicCloud catalog cache
(``.academiccloud_models.json``) and its pidfile (``api/api.pid``).
By default they sit where they always did, in the repository. Setting
``CHAT_STATE_DIR`` moves all of them, by file name, into that directory;
the Docker image points it at a mounted volume so the state survives
container restarts and the image's source tree stays read-only.
``eval/llm_lanes_v6.py`` honours the same variable for its usage ledger.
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
