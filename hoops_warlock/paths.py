"""Filesystem path resolution for hoops-warlock.

Single source of truth for the SQLite database location. Everything that
opens ``app.db`` should resolve it through here so imports and drivers behave
identically regardless of the current working directory.

The default is ``<repo-root>/app.db``; set ``$HW_DB`` to override (absolute
paths are used as-is, relative paths resolve against the repo root).
"""

from __future__ import annotations

import os
from pathlib import Path

#: Repository root (the parent of the ``hoops_warlock`` package directory).
REPO_ROOT: Path = Path(__file__).resolve().parent.parent


def _resolve_db_path() -> Path:
    override = os.environ.get('HW_DB')
    if override:
        p = Path(override).expanduser()
        return p if p.is_absolute() else (REPO_ROOT / p).resolve()
    return REPO_ROOT / 'app.db'


#: Absolute path to the SQLite database file.
DB_PATH: Path = _resolve_db_path()

#: SQLAlchemy URL for :data:`DB_PATH`.
DB_URL: str = f'sqlite:///{DB_PATH}'