"""Cohort selection for generalized-model training.

Selects the training cohort as the top-N *active* players per NBA team by recent
minutes/game -- even by construction and backwards-looking only (no leakage). This
replaces the legacy career-game-count / position round-robin selection that lived in
build_170p_payload.py, which biased toward durable veterans, had zero team awareness,
included retirees, and excluded current stars past a MAX_GAMES cap.

Every knob is an explicit parameter (no arbitrary / unparameterized truncation):
  - ``active_recency_days``: a player is "active" iff their most recent game is within
    this many days of the data cutoff. Drops retired / long-injured players.
  - ``rank_window_games``: minutes/game is computed over each player's last N games
    (recent form over a stable sample).
  - ``top_per_team``: rotation players taken per team (8 => up to 240 across 30 teams).

Selection reads ONLY the raw game log + the players-table slug map, and never looks
forward from a target. Selected players keep their FULL careers downstream -- the RAM
fix lives in streaming pooling, not in capping games here.

Dependency: the players table must cover the active roster (see backfill_players.py,
which sources it from Kaggle Players.csv). Active players without a slug mapping are
skipped AND reported (never silently lost), so a coverage gap is visible, not hidden.
"""
from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass, field

import pandas as pd

# Filter A: garbage game types dropped at selection time (matches the build's rule).
DEFAULT_GARBAGE_GAME_TYPES = frozenset({"Preseason", "Pre Season", "All-Star Game"})

# Explicit defaults -- parameterized knobs, not magic numbers baked into logic.
DEFAULT_TOP_PER_TEAM = 8
DEFAULT_ACTIVE_RECENCY_DAYS = 60
DEFAULT_RANK_WINDOW_GAMES = 50

# Cohort frame columns produced by select_cohort (downstream engineering reads these).
COHORT_COLUMNS = ["pid", "slug", "position", "team", "mpg_recent",
                  "career_games", "last_game"]


@dataclass
class SelectionReport:
    """Diagnostics for one select_cohort call -- honest about coverage gaps."""

    cutoff: str
    active_floor: str
    top_per_team: int
    n_active_mapped: int
    n_selected: int
    n_teams: int
    active_unmapped: int
    unmapped: list[dict] = field(default_factory=list)
    short_teams: dict[str, int] = field(default_factory=dict)


def load_pid_to_slug(db_path: str) -> dict[int, tuple[str, str | None]]:
    """Build ``{personId:int -> (player_slug, position)}`` from the players table.

    Position may be None (the table only guarantees slug coverage); selection does not
    require a position, so an unmapped-position player is still selectable.
    """
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT player_slug, kaggle_person_id, position FROM players "
            "WHERE kaggle_person_id IS NOT NULL")
        pid2: dict[int, tuple[str, str | None]] = {}
        for slug, pid, pos in cur.fetchall():
            if pid is not None and str(pid).strip().isdigit():
                pid2[int(pid)] = (slug, pos)
        return pid2
    finally:
        conn.close()


def select_cohort(
    full: pd.DataFrame,
    pid2: Mapping[int, tuple[str, str | None]],
    top_per_team: int = DEFAULT_TOP_PER_TEAM,
    active_recency_days: int = DEFAULT_ACTIVE_RECENCY_DAYS,
    rank_window_games: int = DEFAULT_RANK_WINDOW_GAMES,
    garbage_types=DEFAULT_GARBAGE_GAME_TYPES,
) -> tuple[pd.DataFrame, SelectionReport]:
    """Select the cohort: top ``top_per_team`` active players per team by recent mpg.

    Args:
        full: raw game-log frame (PlayerStatistics.csv columns). Filter A is applied
            here, so callers may pass the unfiltered frame (re-filtering is a no-op).
        pid2: ``{personId -> (slug, position)}`` slug map (see load_pid_to_slug).
        top_per_team: rotation players taken per team.
        active_recency_days: active = most recent game within N days of the cutoff.
        rank_window_games: minutes/game ranked over each player's last N games.
        garbage_types: game types dropped before selection (Filter A).

    Returns:
        ``(cohort, report)``. ``cohort`` is a DataFrame with COHORT_COLUMNS sorted by
        team then mpg desc; ``report`` carries coverage diagnostics (cutoff window,
        unmapped actives, teams with fewer than ``top_per_team`` available).
    """
    # Filter A: drop garbage game types at the source.
    if "gameType" in full.columns:
        full = full[~full["gameType"].isin(garbage_types)]
    full = full.copy()
    full["gameDate"] = pd.to_datetime(full["gameDate"], errors="coerce")
    full = full.dropna(subset=["gameDate"])
    cutoff = full["gameDate"].max()
    active_floor = cutoff - pd.Timedelta(days=active_recency_days)

    recs: list[dict] = []
    unmapped: list[dict] = []
    for pid, grp in full.groupby("personId"):
        if pid is None or (isinstance(pid, float) and pd.isna(pid)):
            continue
        try:
            # pandas types groupby keys as Hashable; personId is numeric here.
            pid = int(pid)  # type: ignore
        except (TypeError, ValueError):
            continue
        grp = grp.sort_values("gameDate")
        last = grp["gameDate"].max()
        if last < active_floor:
            continue  # not currently active
        recent = grp.tail(rank_window_games)
        mins = pd.to_numeric(recent["numMinutes"], errors="coerce").fillna(0)
        mpg = float(mins.sum()) / max(1, len(recent))
        team = grp.iloc[-1]["playerteamName"]  # current team = most recent game
        if pid not in pid2:
            lastrow = grp.iloc[-1]
            unmapped.append({
                "pid": pid,
                "name": f"{lastrow.get('firstName', '?')} "
                        f"{lastrow.get('lastName', '?')}".strip(),
                "team": team, "mpg_recent": round(mpg, 1),
                "games": len(grp), "last_game": str(last.date()),
            })
            continue  # no slug -> cannot engineer downstream; surfaced in report
        slug, pos = pid2[pid]
        recs.append({"pid": pid, "slug": slug, "position": pos, "team": team,
                     "mpg_recent": round(mpg, 1), "career_games": len(grp),
                     "last_game": str(last.date())})

    df = pd.DataFrame(recs)
    cutoff_s, floor_s = str(cutoff.date()), str(active_floor.date())

    if df.empty:
        cohort = df.reindex(columns=COHORT_COLUMNS)
        n_active = n_selected = n_teams = 0
        short_teams: dict[str, int] = {}
    else:
        # Top `top_per_team` per team by recent minutes/game -- even by construction.
        cohort = (df.sort_values("mpg_recent", ascending=False)
                    .groupby("team", group_keys=False)
                    .head(top_per_team)
                    .sort_values(["team", "mpg_recent"], ascending=[True, False])
                    .reset_index(drop=True))
        per_team_avail = df.groupby("team").size()
        short_teams = {str(t): int(c)
                       for t, c in per_team_avail[per_team_avail < top_per_team].items()}
        n_active, n_selected = len(df), len(cohort)
        n_teams = int(cohort["team"].nunique())

    report = SelectionReport(
        cutoff=cutoff_s, active_floor=floor_s, top_per_team=top_per_team,
        n_active_mapped=n_active, n_selected=n_selected, n_teams=n_teams,
        active_unmapped=len(unmapped), unmapped=unmapped, short_teams=short_teams)
    return cohort, report