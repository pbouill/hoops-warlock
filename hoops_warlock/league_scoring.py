"""League scoring for 10-category head-to-head fantasy basketball.

Pure logic — no DB, no torch, no model deps. The training/eval harness feeds it
projected stats; it returns per-game categories, weekly team totals, and H2H
category-win results. This is the single source of truth for how the league is
scored (see ``docs/league_rules.md`` §Scoring categories).

League format (confirmed):
- 10 categories: pts, reb, ast, stl, blk, 3pm, td, tov, fg_pct, ft_pct.
- Weekly head-to-head: each category is won by the side with the better weekly
  total; the side winning more categories takes the week; a category tie is no
  win for either side.
- Counts (pts, reb, ast, stl, blk, 3pm, td, tov) sum across a player's games.
- Rates (fg_pct, ft_pct) are Σmakes/Σattempts across the lineup — *not* the mean
  of per-game or per-player percentages.
- ``tov`` is lower-is-better; every other category is higher-is-better.
- ``td`` (triple-double) = a game with ≥10 in three of {pts, reb, ast, stl, blk};
  derived from raw stats, never a direct model target.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

# Stat order the harness supplies. MUST match remote_training.TARGETS; the drift
# is guarded by test_league_scoring.py::test_stat_order_matches_targets.
TARGET_ORDER = (
    "STL", "BLK", "TOV", "FGM", "FGA", "3PM", "3PA", "FTM", "FTA", "OREB", "DREB", "AST",
)
_IDX = {name: i for i, name in enumerate(TARGET_ORDER)}

# The 10 league categories, in a stable order.
CATEGORIES = ("pts", "reb", "ast", "stl", "blk", "3pm", "td", "tov", "fg_pct", "ft_pct")

# Categories where a LOWER weekly total wins (tov is the only inverted one).
LOWER_IS_BETTER = frozenset({"tov"})

# Category key -> GameCategories field ("3pm" is not a valid identifier).
_FIELD = {"3pm": "three_pm"}


@dataclass(frozen=True)
class GameCategories:
    """One player-game's 10 league categories, plus the rate components needed to
    aggregate team rates correctly (Σmakes/Σattempts) at the week level."""

    pts: float
    reb: float
    ast: float
    stl: float
    blk: float
    three_pm: float
    td: float
    tov: float
    fg_pct: float
    ft_pct: float
    # components for weekly team-rate aggregation (not league categories)
    fgm: float
    fga: float
    ftm: float
    fta: float

    def as_dict(self) -> dict[str, float]:
        """The 10 category values (excludes the rate components)."""
        return {c: getattr(self, _FIELD.get(c, c)) for c in CATEGORIES}


def _ratio(num: float, den: float) -> float:
    """Safe division — a player with zero attempts contributes 0.0, not NaN/inf."""
    return float(num) / float(den) if den > 0 else 0.0


def project_categories(stats: np.ndarray) -> GameCategories:
    """Map one player-game's 12 raw stats (TARGET_ORDER) to league categories.

    Rates are per-game here; team weekly rates are re-derived from summed makes/
    attempts in :func:`aggregate_week`. ``td`` is binary for the game (≥10 in three
    of the five major categories). Applying the same deterministic threshold to
    model/naive *projections* under-counts TDs (a joint event across stats) —
    acceptable for a first harness; flagged in the roadmap.
    """
    s = np.asarray(stats, dtype=np.float64)
    fgm = s[_IDX["FGM"]]
    fga = s[_IDX["FGA"]]
    ftm = s[_IDX["FTM"]]
    fta = s[_IDX["FTA"]]
    three_pm = s[_IDX["3PM"]]
    pts = 2.0 * fgm + three_pm + ftm
    reb = s[_IDX["OREB"]] + s[_IDX["DREB"]]
    ast = s[_IDX["AST"]]
    stl = s[_IDX["STL"]]
    blk = s[_IDX["BLK"]]
    tov = s[_IDX["TOV"]]
    majors = int(pts >= 10) + int(reb >= 10) + int(ast >= 10) + int(stl >= 10) + int(blk >= 10)
    td = 1.0 if majors >= 3 else 0.0
    return GameCategories(
        pts=pts, reb=reb, ast=ast, stl=stl, blk=blk, three_pm=three_pm, td=td,
        tov=tov, fg_pct=_ratio(fgm, fga), ft_pct=_ratio(ftm, fta),
        fgm=fgm, fga=fga, ftm=ftm, fta=fta,
    )


def aggregate_week(games: Sequence[GameCategories]) -> dict[str, float]:
    """Aggregate a roster's player-games into weekly team category totals.

    Counts sum; rates come from summed makes/attempts (Σmakes/Σattempts), never the
    mean of per-game rates; ``tov`` sums (and is lower-is-better at matchup time).
    An empty week yields all-zero totals.
    """
    games = list(games)
    if not games:
        return {c: 0.0 for c in CATEGORIES}

    def total(field: str) -> float:
        return float(sum(getattr(g, field) for g in games))

    fgm, fga = total("fgm"), total("fga")
    ftm, fta = total("ftm"), total("fta")
    return {
        "pts": total("pts"),
        "reb": total("reb"),
        "ast": total("ast"),
        "stl": total("stl"),
        "blk": total("blk"),
        "3pm": total("three_pm"),
        "td": total("td"),
        "tov": total("tov"),
        "fg_pct": _ratio(fgm, fga),
        "ft_pct": _ratio(ftm, fta),
    }


@dataclass(frozen=True)
class MatchupResult:
    """Weekly H2H resolution: per-category winner + win counts. Ties = no win."""

    winners: dict[str, str]  # category -> "home" | "away" | "tie"
    home_wins: int
    away_wins: int

    @property
    def home_takes_week(self) -> bool:
        return self.home_wins > self.away_wins

    @property
    def away_takes_week(self) -> bool:
        return self.away_wins > self.home_wins


def resolve_matchup(home: dict[str, float], away: dict[str, float]) -> MatchupResult:
    """Resolve a weekly H2H from two teams' category totals.

    For each category the better side wins (lower wins for ``tov``); equal totals
    are ties and count for neither side.
    """
    winners: dict[str, str] = {}
    home_wins = away_wins = 0
    for cat in CATEGORIES:
        h = float(home.get(cat, 0.0))
        a = float(away.get(cat, 0.0))
        if h == a:
            winners[cat] = "tie"
            continue
        home_better = (h < a) if cat in LOWER_IS_BETTER else (h > a)
        if home_better:
            winners[cat] = "home"
            home_wins += 1
        else:
            winners[cat] = "away"
            away_wins += 1
    return MatchupResult(winners=winners, home_wins=home_wins, away_wins=away_wins)