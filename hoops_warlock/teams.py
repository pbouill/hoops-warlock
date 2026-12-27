"""Canonical NBA team identity — one registry, one resolver.

Team identifiers used to live in four places that drifted apart:

===========================  ==================================================
``availability``             nickname -> abbrev map for the ESPN injury feed
``team_mapping.json``        slug -> abbrev snapshot (996 players, interim)
``team_roster.TEAM_MAPPING`` hand-written slug -> abbrev (stale by construction)
``tokenization``             frozen team vocab for trained tokenizers
===========================  ==================================================

plus ``nba_teams.team_code`` in the db. This module is the single source of
truth for *what a team is* (code, nickname, city, display name) and for turning
any of those spellings into the canonical code. Pure data + pure functions: no
db, no torch, no network.

Player -> team resolution
-------------------------
The ``players`` table carries an integer ``nba_team_id`` but no team *name*, so
every caller had to join ``nba_teams`` (or worse, consult a stale snapshot) to
answer "who does this player play for?". The db-facing helpers at the bottom
keep ``players.nba_team_name`` populated and give one read hook
(:func:`player_team`) that answers from the column, falling back to the
``nba_team_id`` join when the column is missing or stale.

``nba_team_name`` stores the **canonical code** (``"LAL"``), because that is
what every consumer matches on (Yahoo screenshots, the ESPN feed, cohort CSVs).
:func:`player_team` normalizes whatever it finds, so a nickname or display name
in that column still resolves; use :meth:`TeamInfo.display_name` when a human
needs the full name.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = str(REPO_ROOT / "app.db")


@dataclass(frozen=True)
class TeamInfo:
    """One NBA franchise. ``abbrev`` is the canonical 3-letter code."""

    abbrev: str
    nickname: str
    city: str

    @property
    def display_name(self) -> str:
        """ESPN-style full name, e.g. ``"Los Angeles Lakers"``."""
        return f"{self.city} {self.nickname}"


# The 30 active franchises, sorted by canonical code.
TEAMS: tuple[TeamInfo, ...] = (
    TeamInfo("ATL", "Hawks", "Atlanta"),
    TeamInfo("BOS", "Celtics", "Boston"),
    TeamInfo("BKN", "Nets", "Brooklyn"),
    TeamInfo("CHA", "Hornets", "Charlotte"),
    TeamInfo("CHI", "Bulls", "Chicago"),
    TeamInfo("CLE", "Cavaliers", "Cleveland"),
    TeamInfo("DAL", "Mavericks", "Dallas"),
    TeamInfo("DEN", "Nuggets", "Denver"),
    TeamInfo("DET", "Pistons", "Detroit"),
    TeamInfo("GSW", "Warriors", "San Francisco"),
    TeamInfo("HOU", "Rockets", "Houston"),
    TeamInfo("IND", "Pacers", "Indianapolis"),
    TeamInfo("LAC", "Clippers", "Inglewood"),
    TeamInfo("LAL", "Lakers", "Los Angeles"),
    TeamInfo("MEM", "Grizzlies", "Memphis"),
    TeamInfo("MIA", "Heat", "Miami"),
    TeamInfo("MIL", "Bucks", "Milwaukee"),
    TeamInfo("MIN", "Timberwolves", "Minneapolis"),
    TeamInfo("NOP", "Pelicans", "New Orleans"),
    TeamInfo("NYK", "Knicks", "New York"),
    TeamInfo("OKC", "Thunder", "Oklahoma City"),
    TeamInfo("ORL", "Magic", "Orlando"),
    TeamInfo("PHI", "76ers", "Philadelphia"),
    TeamInfo("PHX", "Suns", "Phoenix"),
    TeamInfo("POR", "Trail Blazers", "Portland"),
    TeamInfo("SAC", "Kings", "Sacramento"),
    TeamInfo("SAS", "Spurs", "San Antonio"),
    TeamInfo("TOR", "Raptors", "Toronto"),
    TeamInfo("UTA", "Jazz", "Salt Lake City"),
    TeamInfo("WAS", "Wizards", "Washington"),
)

BY_ABBREV: dict[str, TeamInfo] = {t.abbrev: t for t in TEAMS}

# Nickname (and short alias) -> canonical code. Superset of the abbreviations:
# feeds and screenshots use whichever spelling they happen to have.
NICKNAME2ABBREV: dict[str, str] = {
    **{t.nickname: t.abbrev for t in TEAMS},
    "Blazers": "POR",       # short form of "Trail Blazers"
}

# Nicknames sorted longest-first: "Trail Blazers" must be tried before a shorter
# suffix that would also match ("Blazers").
_NICKNAMES_BY_LENGTH = sorted(NICKNAME2ABBREV, key=len, reverse=True)


def abbreviations() -> tuple[str, ...]:
    """The 30 canonical codes, in registry order."""
    return tuple(t.abbrev for t in TEAMS)


def by_abbrev(value: str | None) -> TeamInfo | None:
    """Look up a team by canonical code (case-insensitive); None if unknown."""
    if not value:
        return None
    return BY_ABBREV.get(str(value).strip().upper())


def normalize(value: str | None) -> str | None:
    """Canonicalize any team spelling to its code, or None if unrecognised.

    Accepts a code (``"lal"``), a nickname (``"Lakers"``), a short alias
    (``"Blazers"``), or an ESPN-style display name (``"Los Angeles Lakers"``).
    """
    if not value:
        return None
    text = str(value).strip()
    if not text:
        return None
    direct = by_abbrev(text)
    if direct is not None:
        return direct.abbrev
    lowered = text.lower()
    for nick in _NICKNAMES_BY_LENGTH:
        if lowered == nick.lower():
            return NICKNAME2ABBREV[nick]
        if lowered.endswith(nick.lower()):
            return NICKNAME2ABBREV[nick]
    return None


def espn_team_to_abbrev(display_name: str | None) -> str | None:
    """Map an ESPN team ``displayName`` (``"Phoenix Suns"``) to a canonical code.

    Suffix-matches the nickname, longest first, so ``"Portland Trail Blazers"``
    resolves to POR and not to a shorter alias.
    """
    return normalize(display_name)


def team_from_opponent(opponent: str | None) -> str | None:
    """Canonical code of the *home/first* team in a matchup string.

    Kaggle-style opponent fields name both sides (``"DEN vs. UTA"``,
    ``"LAL @ BOS"``); the player's own team is the leading token. Returns None
    when the string does not start with a recognised code.
    """
    if not opponent:
        return None
    head = str(opponent).strip()[:3]
    team = by_abbrev(head) if len(head) == 3 else None
    return team.abbrev if team is not None else None


# ---------------------------------------------------------------------------
# Frozen tokenizer vocab
# ---------------------------------------------------------------------------

# Historical team vocab baked into trained tokenizers. ``CHO`` is a legacy
# Charlotte code that no longer exists but CANNOT be dropped: team token ids are
# positional, so removing it would shift every later team's id and invalidate
# checkpoints. Kept here so the list lives in one place, not because it is
# current — new code should use :func:`abbreviations`.
FROZEN_TEAM_VOCAB: tuple[str, ...] = (
    "ATL", "BOS", "BKN", "CHA", "CHI", "CHO", "CLE", "DAL", "DEN", "DET",
    "GSW", "HOU", "IND", "LAC", "LAL", "MEM", "MIA", "MIL", "MIN", "NOP",
    "NYK", "OKC", "ORL", "PHI", "PHX", "POR", "SAC", "SAS", "TOR", "UTA", "WAS",
)


# ---------------------------------------------------------------------------
# Db bridge: players.nba_team_name
# ---------------------------------------------------------------------------

def _has_column(con: sqlite3.Connection, table: str, column: str) -> bool:
    rows = con.execute(f"PRAGMA table_info({table})").fetchall()
    return any(r[1] == column for r in rows)


def ensure_team_name_column(con: sqlite3.Connection) -> bool:
    """Add ``players.nba_team_name`` if absent. Returns True when added."""
    if _has_column(con, "players", "nba_team_name"):
        return False
    con.execute("ALTER TABLE players ADD COLUMN nba_team_name TEXT")
    return True


def _team_code_by_id(con: sqlite3.Connection) -> dict[int, str]:
    """``nba_teams.id`` -> canonical code (registry-normalized)."""
    out: dict[int, str] = {}
    for row in con.execute("SELECT id, team_code FROM nba_teams"):
        code = normalize(row[1])
        if code is not None:
            out[int(row[0])] = code
    return out


def backfill_player_team_names(
    con: sqlite3.Connection,
    *,
    slug_teams: Mapping[str, str] | None = None,
) -> dict[str, int]:
    """Populate ``players.nba_team_name``; returns a count per source.

    Two sources, in precedence order:

    1. ``nba_team_id`` -> ``nba_teams.team_code`` (authoritative, but only
       covers players the index has already resolved);
    2. ``slug_teams`` — an explicit slug -> team mapping supplied by the caller
       (e.g. a refreshed roster snapshot) for players source 1 does not cover.

    Existing values are only rewritten when they differ from the resolved code,
    so re-running is cheap and idempotent.
    """
    ensure_team_name_column(con)
    counts = {"from_team_id": 0, "from_slug_map": 0, "unchanged": 0, "unresolved": 0}

    by_id = _team_code_by_id(con)
    rows = con.execute(
        "SELECT player_slug, nba_team_id, nba_team_name FROM players"
    ).fetchall()

    for slug, team_id, current in rows:
        code = by_id.get(int(team_id)) if team_id is not None else None
        source = "from_team_id"
        if code is None and slug_teams:
            code = normalize(slug_teams.get(slug))
            source = "from_slug_map"
        if code is None:
            counts["unresolved"] += 1
            continue
        if current == code:
            counts["unchanged"] += 1
            continue
        con.execute(
            "UPDATE players SET nba_team_name = :code, updated_at = CURRENT_TIMESTAMP "
            "WHERE player_slug = :slug",
            {"code": code, "slug": slug},
        )
        counts[source] += 1
    con.commit()
    return counts


def player_team(
    con: sqlite3.Connection,
    slug: str,
    *,
    refresh: bool = False,
) -> str | None:
    """Canonical team code for ``slug`` — the refresh-on-read hook.

    Reads ``players.nba_team_name`` when it is populated; otherwise falls back
    to the ``nba_team_id`` -> ``nba_teams.team_code`` join. With ``refresh=True``
    the fallback result is written back to the column, so the next read is a
    straight column hit. Returns None when the player is unknown or has no team.
    """
    if _has_column(con, "players", "nba_team_name"):
        row = con.execute(
            "SELECT nba_team_name FROM players WHERE player_slug = ?", (slug,)
        ).fetchone()
        if row is not None:
            code = normalize(row[0])
            if code is not None:
                return code

    row = con.execute(
        "SELECT t.team_code FROM players p "
        "LEFT JOIN nba_teams t ON p.nba_team_id = t.id "
        "WHERE p.player_slug = ?",
        (slug,),
    ).fetchone()
    if row is None:
        return None
    code = normalize(row[0])
    if code is not None and refresh and _has_column(con, "players", "nba_team_name"):
        con.execute(
            "UPDATE players SET nba_team_name = :code, updated_at = CURRENT_TIMESTAMP "
            "WHERE player_slug = :slug",
            {"code": code, "slug": slug},
        )
        con.commit()
    return code


def display_name(code: str | None) -> str | None:
    """Human-readable team name for a code/nickname/alias, else None."""
    team = by_abbrev(normalize(code))
    return team.display_name if team else None


def load_slug_team_map(path: str | Path | None = None) -> dict[str, str]:
    """Load the interim slug -> canonical-code snapshot (``team_mapping.json``).

    The players table only resolves ``nba_team_id`` for a fraction of its rows,
    so a refreshed snapshot is the fallback source for
    :func:`backfill_player_team_names`. Values are normalized through
    :func:`normalize`, so an entry spelled ``"Los Angeles Lakers"`` still lands
    as ``"LAL"``; unrecognised spellings are dropped rather than passed through.
    Returns ``{}`` when the snapshot is absent.
    """
    src = Path(path) if path is not None else REPO_ROOT / "team_mapping.json"
    if not src.exists():
        return {}
    raw = json.loads(src.read_text())
    if not isinstance(raw, dict):
        return {}
    out: dict[str, str] = {}
    for slug, value in raw.items():
        code = normalize(value)
        if code is not None:
            out[str(slug)] = code
    return out


def refresh_player_team_names(
    db_path: str | Path | None = None,
    *,
    slug_map_path: str | Path | None = None,
) -> dict[str, int]:
    """Backfill ``players.nba_team_name`` in the repo database.

    Convenience wrapper around :func:`backfill_player_team_names` that opens the
    db itself; returns the same per-source counts.
    """
    con = sqlite3.connect(str(db_path) if db_path else DEFAULT_DB_PATH)
    try:
        return backfill_player_team_names(
            con, slug_teams=load_slug_team_map(slug_map_path)
        )
    finally:
        con.close()


if __name__ == "__main__":  # pragma: no cover - manual entry point
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", default=DEFAULT_DB_PATH, help="sqlite db path")
    parser.add_argument("--slug-map", default=None, help="team_mapping.json path")
    args = parser.parse_args()
    print(refresh_player_team_names(args.db, slug_map_path=args.slug_map))