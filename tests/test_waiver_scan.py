"""Tests for the waiver scan (pure ranking: fake projections, no model/DB)."""
from __future__ import annotations

import pytest

from hoops_warlock.league_scoring import CATEGORIES
from hoops_warlock.waiver_scan import waiver_scan

# deficits: want pts/reb/ast help, nothing else; tov deficit negative
# (roster is OVER the turnover budget -> high-tov FAs score down).
DEFICITS = {c: 0.0 for c in CATEGORIES}
DEFICITS.update({"pts": 10.0, "reb": 5.0, "ast": 3.0, "tov": -2.0})

SCORER = {"pts": 20.0, "reb": 8.0, "ast": 4.0, "stl": 1.0, "blk": 0.5,
          "3pm": 2.0, "td": 0.0, "tov": 2.0, "fg_pct": 0.5, "ft_pct": 0.8}
CLEAN = {"pts": 5.0, "reb": 2.0, "ast": 1.0, "stl": 0.5, "blk": 0.2,
         "3pm": 0.5, "td": 0.0, "tov": 0.5, "fg_pct": 0.5, "ft_pct": 0.8}


def test_deficit_categories_drive_the_ranking():
    fas = {"s1": SCORER, "s2": CLEAN}
    games = {"s1": 4, "s2": 4}
    out = waiver_scan(fas, games, DEFICITS)
    assert [t.slug for t in out] == ["s1", "s2"]
    # s1: pts 20*4=80 (w=10 -> 800), reb 32 (w=5 -> 160), ast 16 (w=3 -> 48),
    # tov 8 (w=-2 -> -16); non-deficit cats weigh 0.
    assert out[0].score == pytest.approx(800 + 160 + 48 - 16)


def test_games_weighting_halves_a_two_game_player():
    fas = {"s1": SCORER, "s2": SCORER}
    games = {"s1": 4, "s2": 2}
    out = waiver_scan(fas, games, DEFICITS)
    assert out[0].score == pytest.approx(2 * out[1].score)
    assert out[0].games == 4 and out[1].games == 2


def test_high_turnover_fa_scores_down_under_negative_tov_deficit():
    # identical except tov: the only difference is the turnover penalty
    sloppy = dict(CLEAN, tov=6.0)
    fas = {"clean": CLEAN, "sloppy": sloppy}
    games = {"clean": 4, "sloppy": 4}
    out = waiver_scan(fas, games, DEFICITS)
    clean_score = next(t.score for t in out if t.slug == "clean")
    sloppy_score = next(t.score for t in out if t.slug == "sloppy")
    # tov delta: (6.0-0.5)*4 games * w(-2) = -44
    assert sloppy_score == pytest.approx(clean_score - 44.0)
    assert out[0].slug == "clean"


def test_weights_override_deficits():
    fas = {"s1": SCORER}
    games = {"s1": 4}
    # only blk matters now: 0.5 * 4 * w
    out = waiver_scan(fas, games, DEFICITS, weights={c: 0.0 for c in CATEGORIES} | {"blk": 2.0})
    assert out[0].score == pytest.approx(0.5 * 4 * 2.0)


def test_covers_lists_contributed_deficit_categories():
    out = waiver_scan({"s1": SCORER}, {"s1": 4}, DEFICITS)
    assert out[0].covers == ("pts", "reb", "ast")  # tov deficit negative -> not covered
    # a zero-contribution category is never 'covered' even with positive weight
    out2 = waiver_scan({"s1": {**SCORER, "ast": 0.0}}, {"s1": 4}, DEFICITS)
    assert "ast" not in out2[0].covers


def test_top_n_and_tie_break_by_slug():
    fas = {f"s{i}": CLEAN for i in range(5)}
    games = {s: 4 for s in fas}
    out = waiver_scan(fas, games, DEFICITS, top_n=2)
    assert len(out) == 2
    assert [t.slug for t in out] == sorted(fas)[:2]  # identical scores -> slug order


def test_zero_games_is_allowed_and_scores_zero():
    out = waiver_scan({"s1": SCORER}, {"s1": 0}, DEFICITS)
    assert out[0].score == 0.0
    assert out[0].weekly["pts"] == 0.0


def test_validation():
    fas = {"s1": SCORER}
    with pytest.raises(ValueError, match="deficits"):
        waiver_scan(fas, {"s1": 4}, {"pts": 1.0})
    with pytest.raises(ValueError, match="weights"):
        waiver_scan(fas, {"s1": 4}, DEFICITS, weights={"pts": 1.0})
    with pytest.raises(ValueError, match="games"):
        waiver_scan(fas, {}, DEFICITS)
    with pytest.raises(ValueError, match="top_n"):
        waiver_scan(fas, {"s1": 4}, DEFICITS, top_n=0)
    with pytest.raises(ValueError, match="negative"):
        waiver_scan(fas, {"s1": -1}, DEFICITS)