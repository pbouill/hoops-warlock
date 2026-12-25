"""Tests for league_scoring — the 10-category H2H scoring core."""

from __future__ import annotations

import numpy as np
import pytest

from hoops_warlock.league_scoring import (
    CATEGORIES,
    TARGET_ORDER,
    aggregate_week,
    project_categories,
    resolve_matchup,
)


def _stats(stl=0, blk=0, tov=0, fgm=0, fga=0, three_pm=0, three_pa=0,
           ftm=0, fta=0, oreb=0, drb=0, ast=0) -> np.ndarray:
    """Build a 12-stat vector in TARGET_ORDER (STL BLK TOV FGM FGA 3PM 3PA FTM FTA OREB DREB AST)."""
    return np.array(
        [stl, blk, tov, fgm, fga, three_pm, three_pa, ftm, fta, oreb, drb, ast],
        dtype=np.float64,
    )


def test_stat_order_matches_remote_training_targets():
    # drift guard: league_scoring must agree with the model's TARGETS order
    from hoops_warlock.remote_training import TARGETS

    assert list(TARGET_ORDER) == list(TARGETS)


def test_project_categories_counts_and_rates():
    gc = project_categories(_stats(stl=2, blk=1, tov=3, fgm=8, fga=15, three_pm=2,
                                   three_pa=5, ftm=4, fta=5, oreb=1, drb=6, ast=7))
    assert gc.pts == pytest.approx(2 * 8 + 2 + 4)   # 22
    assert gc.reb == pytest.approx(1 + 6)            # 7
    assert gc.ast == pytest.approx(7)
    assert gc.stl == pytest.approx(2)
    assert gc.blk == pytest.approx(1)
    assert gc.three_pm == pytest.approx(2)
    assert gc.tov == pytest.approx(3)
    assert gc.fg_pct == pytest.approx(8 / 15)
    assert gc.ft_pct == pytest.approx(4 / 5)
    assert (gc.fgm, gc.fga, gc.ftm, gc.fta) == pytest.approx((8, 15, 4, 5))


def test_as_dict_returns_ten_categories():
    gc = project_categories(_stats(fgm=5, fga=10))
    d = gc.as_dict()
    assert set(d) == set(CATEGORIES)
    assert d["3pm"] == pytest.approx(gc.three_pm)


def test_triple_double_detected():
    # pts=10 (fgm=5), reb=10 (4+6), ast=10 -> three majors >= 10
    gc = project_categories(_stats(fgm=5, ftm=0, oreb=4, drb=6, ast=10))
    assert gc.td == 1.0


def test_not_a_triple_double():
    # only pts >= 10
    gc = project_categories(_stats(fgm=5, ftm=0, oreb=2, drb=3, ast=4))
    assert gc.td == 0.0


def test_two_majors_is_not_triple_double():
    # pts=12, reb=10, ast=9 -> only two majors >= 10
    gc = project_categories(_stats(fgm=6, ftm=0, oreb=5, drb=5, ast=9))
    assert gc.td == 0.0


def test_rate_guard_zero_attempts():
    gc = project_categories(_stats(fgm=0, fga=0, ftm=0, fta=0))
    assert gc.fg_pct == 0.0
    assert gc.ft_pct == 0.0


def test_aggregate_week_sums_counts_and_rates_by_makes_over_attempts():
    a = project_categories(_stats(fgm=10, fga=20, stl=1, ast=3, oreb=2, drb=3))
    b = project_categories(_stats(fgm=1, fga=10, tov=2, ast=2))
    totals = aggregate_week([a, b])
    assert totals["pts"] == pytest.approx(20 + 2)     # 22
    assert totals["reb"] == pytest.approx(5 + 0)      # 5
    assert totals["ast"] == pytest.approx(3 + 2)      # 5
    assert totals["stl"] == pytest.approx(1)
    assert totals["tov"] == pytest.approx(2)
    # rate = Σmakes/Σattempts = 11/30 ≈ 0.3667, NOT the mean of per-game rates
    # (0.5 and 0.1 -> 0.3). This is the aggregation trap the league avoids.
    assert totals["fg_pct"] == pytest.approx(11 / 30)
    assert totals["fg_pct"] != pytest.approx(0.3)


def test_aggregate_week_empty_is_zeros():
    totals = aggregate_week([])
    assert all(totals[c] == 0.0 for c in CATEGORIES)


def test_resolve_matchup_directions_and_ties():
    home = {c: 0.0 for c in CATEGORIES}
    away = {c: 0.0 for c in CATEGORIES}
    home["pts"] = 100.0
    away["pts"] = 90.0          # home wins (higher)
    home["tov"] = 10.0
    away["tov"] = 15.0          # home wins (lower is better)
    home["reb"] = 50.0
    away["reb"] = 50.0          # tie -> no win
    home["fg_pct"] = 0.5
    away["fg_pct"] = 0.4        # home wins
    res = resolve_matchup(home, away)
    assert res.winners["pts"] == "home"
    assert res.winners["tov"] == "home"
    assert res.winners["reb"] == "tie"
    assert res.winners["fg_pct"] == "home"
    assert res.home_wins == 3
    assert res.away_wins == 0
    assert res.home_takes_week


def test_resolve_matchup_all_tie_takes_no_week():
    totals = {c: 5.0 for c in CATEGORIES}
    res = resolve_matchup(totals, dict(totals))
    assert res.home_wins == 0
    assert res.away_wins == 0
    assert not res.home_takes_week
    assert not res.away_takes_week


def test_resolve_matchup_away_wins_lower_tov():
    home = {c: 0.0 for c in CATEGORIES}
    away = {c: 0.0 for c in CATEGORIES}
    home["tov"] = 20.0
    away["tov"] = 5.0           # away has fewer -> away wins the inverted category
    res = resolve_matchup(home, away)
    assert res.winners["tov"] == "away"
    assert res.away_wins == 1