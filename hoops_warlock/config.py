"""Application settings, resolved lazily from the environment.

Importing this module never reads Yahoo credentials or crashes on a missing
env: every env-backed setting is a lazy attribute (PEP 562 ``__getattr__``)
resolved on first access and cached. The OAuth/league paths need the Yahoo
settings; the ML/projection paths must never touch them.

A repo-root ``.env`` is loaded at import (missing file is a no-op; CI injects
env vars directly). It is anchored to the repo root rather than the cwd so
behavior is identical no matter where the process was started.
"""

from __future__ import annotations

import os
import secrets
from typing import TYPE_CHECKING, Any, Callable

from dotenv import load_dotenv

from hoops_warlock.paths import REPO_ROOT

DEFAULT_PORT = 8888

load_dotenv(REPO_ROOT / '.env', override=True)


def _require_int(name: str) -> int:
    raw = os.environ.get(name)
    if raw is None:
        raise RuntimeError(
            f'{name} is not set. Provide it via the repo-root .env or the '
            'environment. Yahoo settings are only needed by the OAuth/league '
            'paths -- importing the package and the ML/projection path never '
            'require them.'
        )
    return int(raw)


_LAZY: dict[str, Callable[[], Any]] = {
    'YAHOO_CLIENT_ID': lambda: os.getenv('YAHOO_CLIENT_ID'),
    'YAHOO_CLIENT_SECRET': lambda: os.getenv('YAHOO_CLIENT_SECRET'),
    'YAHOO_APP_ID': lambda: os.getenv('YAHOO_APP_ID'),
    'YAHOO_LEAGUE_ID': lambda: _require_int('YAHOO_LEAGUE_ID'),
    'NGROK_ENDPOINT': lambda: os.getenv('NGROK_ENDPOINT'),
    'NGROK_AUTHTOKEN': lambda: os.getenv('NGROK_AUTHTOKEN'),
    'PORT': lambda: int(os.getenv('UVICORN_PORT', DEFAULT_PORT)),
    'LOG_LEVEL': lambda: os.getenv('LOG_LEVEL', 'INFO'),
    'SESSION_KEY': lambda: os.getenv('SESSION_KEY', secrets.token_hex(32)),
}

_cache: dict[str, Any] = {}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        if name not in _cache:
            _cache[name] = _LAZY[name]()
        return _cache[name]
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


if TYPE_CHECKING:
    # Static types for the lazy attributes above (runtime values come from
    # ``__getattr__``).
    YAHOO_CLIENT_ID: str | None
    YAHOO_CLIENT_SECRET: str | None
    YAHOO_APP_ID: str | None
    YAHOO_LEAGUE_ID: int
    NGROK_ENDPOINT: str | None
    NGROK_AUTHTOKEN: str | None
    PORT: int
    LOG_LEVEL: str
    SESSION_KEY: str