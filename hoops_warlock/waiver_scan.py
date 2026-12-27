"""Waiver scan: rank free agents by projected category value vs. roster deficits.

The ranking is pure arithmetic on numbers the caller already has -- no model,
DB or network here:

- ``free_agents``: per-game category projections (the usual source is
  ``player_projection.ProjectionContext``; until the Yahoo free-agent pool
  lands, the pool itself can be a manually maintained list in the league
  config).
- ``games``: games played that week per slug -- a player on 2 games is worth
  roughly half a 4-game player at equal per-game value, so contributions are
  games-weighted before anything else.
- ``deficits``: the roster's per-category weekly shortfall, SIGNED. Positive
  means "we want more production here"; for ``tov`` the league is
  lower-is-better, so a roster that needs FEWER turnovers carries a negative
  tov deficit and high-turnover free agents score down accordingly. The
  digest/opponent-forecast layer owns deriving these; this module just spends
  them.

Score = sum over categories of ``weight[c] * games * per_game[c]``, where the
default weight IS the deficit (a category the roster does not lack contributes
nothing no matter how much the free agent produces there). ``weights`` can
override the deficits when the caller wants a different emphasis. Ties break
by slug so the ranking is deterministic.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from .league_scoring import CATEGORIES


@dataclass(frozen=True)
class WaiverTarget:
    slug: str
    score: float
    games: int
    weekly: dict[str, float]   # games-weighted per-category contribution
    covers: tuple[str, ...]    # deficit categories this FA contributes to


def waiver_scan(
    free_agents: Mapping[str, Mapping[str, float]],
    games: Mapping[str, int],
    deficits: Mapping[str, float],
    *,
    weights: Mapping[str, float] | None = None,
    top_n: int = 10,
) -> list[WaiverTarget]:
    """Ranked waiver targets, best score first (ties: slug ascending).

    Raises ``ValueError`` on incomplete inputs.
    """
    missing_def = [c for c in CATEGORIES if c not in deficits]
    if missing_def:
        raise ValueError(f"deficits missing categories: {missing_def}")
    if weights is not None:
        missing_w = [c for c in CATEGORIES if c not in weights]
        if missing_w:
            raise ValueError(f"weights missing categories: {missing_w}")
    if top_n < 1:
        raise ValueError("top_n must be >= 1")

    w = dict(weights) if weights is not None else dict(deficits)

    targets: list[WaiverTarget] = []
    for slug, per_game in free_agents.items():
        g = games.get(slug)
        if g is None:
            raise ValueError(f"no games-this-week count for free agent {slug!r}")
        if g < 0:
            raise ValueError(f"negative game count for {slug!r}")
        weekly = {c: float(per_game.get(c, 0.0)) * g for c in CATEGORIES}
        score = sum(w[c] * weekly[c] for c in CATEGORIES)
        covers = tuple(c for c in CATEGORIES if w[c] > 0 and weekly[c] > 0)
        targets.append(WaiverTarget(slug=slug, score=score, games=g,
                                    weekly=weekly, covers=covers))

    targets.sort(key=lambda t: (-t.score, t.slug))
    return targets[:top_n]