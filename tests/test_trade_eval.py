"""Tests for the trade evaluator (pure logic: fake projections, no model/DB)."""
from __future__ import annotations

import pytest

from hoops_warlock import trade_eval
from hoops_warlock.league_scoring import CATEGORIES, GameCategories


def _gc(pts=0.0, reb=0.0, ast=0.0, stl=0.0, blk=0.0, three_pm=0.0, td=0.0, tov=0.0,
        fgm=0.0, fga=0.0, ftm=0.0, fta=0.0) -> GameCategories:
    return GameCategories(
        pts=pts, reb=reb, ast=ast, stl=stl, blk=blk, three_pm=three_pm, td=td,
        tov=tov, fg_pct=(fgm / fga if fga else 0.0), ft_pct=(ftm / fta if fta else 0.0),
        fgm=fgm, fga=fga, ftm=ftm, fta=fta,
    )


STAR = _gc(pts=30, reb=10, ast=5, stl=1, blk=1, three_pm=3, tov=4,
           fgm=10, fga=20, ftm=7, fta=8)
ROLE = _gc(pts=8, reb=3, ast=2, stl=0.5, blk=0.2, three_pm=1, tov=1,
           fgm=3, fga=8, ftm=1, fta=2)

PROJ = {"star": STAR, "roleA": ROLE, "roleB": ROLE, "roleC": ROLE}
OURS = ["star", "roleA"]
THEIRS = ["roleB", "roleC"]


def _fake_project(calls=None):
    def project(slugs):
        if calls is not None:
            calls.append(sorted(slugs))
        return {s: PROJ[s] for s in slugs}
    return project


def _cat(ev: trade_eval.TradeEval, cat: str) -> trade_eval.CategoryDelta:
    return next(c for c in ev.cats if c.cat == cat)


# --------------------------------------------------------------------------
# totals and winner flips
# --------------------------------------------------------------------------

def test_totals_move_with_the_players():
    ev = trade_eval.evaluate_trade(_fake_project(), OURS, THEIRS, ["star"], ["roleB"])
    assert ev.our_before["pts"] == pytest.approx(38.0)   # star 30 + role 8
    assert ev.our_after["pts"] == pytest.approx(16.0)    # role + role
    assert ev.their_before["pts"] == pytest.approx(16.0)
    assert ev.their_after["pts"] == pytest.approx(38.0)  # star landed on their side
    assert ev.outgoing == ("star",) and ev.incoming == ("roleB",)


def test_star_flip_and_tov_flip():
    ev = trade_eval.evaluate_trade(_fake_project(), OURS, THEIRS, ["star"], ["roleB"])
    # we lose pts/reb (star's production) ...
    pts = _cat(ev, "pts")
    assert pts.winner_before == "us" and pts.winner_after == "them"
    assert "pts" in ev.flipped_to_them
    # ... and win tov: the high-turnover star leaves our side (tov lower-is-better)
    tov = _cat(ev, "tov")
    assert tov.winner_before == "them" and tov.winner_after == "us"
    assert "tov" in ev.flipped_to_us
    # before: us wins 8 cats (all but tov, td ties); after: only tov
    assert ev.our_wins_before == 8
    assert ev.our_wins_after == 1
    assert ev.win_delta == -7
    assert sorted(ev.flipped_to_them) == sorted(
        c for c in ("pts", "reb", "ast", "stl", "blk", "3pm", "fg_pct", "ft_pct"))


def test_rates_aggregate_makes_over_attempts_not_player_means():
    # a: 8/10 (0.8), b: 2/20 (0.1), x(ROLE): 3/8 (0.375)
    # team fg_pct after = (8+2+3)/(10+20+8) = 13/38, NOT mean(0.8, 0.1, 0.375)
    a = _gc(pts=20, fgm=8, fga=10)
    b = _gc(pts=6, fgm=2, fga=20)
    proj = {"a": a, "b": b, "x": ROLE, "y": ROLE}
    ev = trade_eval.evaluate_trade(
        lambda slugs: {s: proj[s] for s in slugs},
        ["a", "b"], ["x", "y"], [], ["x"])
    assert ev.our_after["fg_pct"] == pytest.approx(13.0 / 38.0)


def test_tie_when_totals_equal():
    proj = {"p1": ROLE, "p2": ROLE}
    ev = trade_eval.evaluate_trade(
        lambda slugs: {s: proj[s] for s in slugs}, ["p1"], ["p2"], [], [])
    assert all(c.winner_before == "tie" for c in ev.cats)
    assert ev.our_wins_before == 0


# --------------------------------------------------------------------------
# projection contract
# --------------------------------------------------------------------------

def test_projection_called_once_with_the_union():
    calls: list = []
    trade_eval.evaluate_trade(_fake_project(calls), OURS, THEIRS, ["star"], ["roleB"])
    assert calls == [sorted(set(OURS) | set(THEIRS))]


def test_missing_projection_raises():
    with pytest.raises(ValueError, match="missing"):
        trade_eval.evaluate_trade(
            lambda slugs: {"star": STAR}, OURS, THEIRS, ["star"], ["roleB"])


# --------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------

def test_outgoing_must_be_on_our_roster():
    with pytest.raises(ValueError, match="outgoing"):
        trade_eval.evaluate_trade(_fake_project(), OURS, THEIRS, ["roleB"], ["roleB"])


def test_incoming_must_be_on_their_roster():
    with pytest.raises(ValueError, match="incoming"):
        trade_eval.evaluate_trade(_fake_project(), OURS, THEIRS, ["star"], ["star"])


def test_duplicate_slugs_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        trade_eval.evaluate_trade(_fake_project(), ["star", "star"], THEIRS, ["star"], ["roleB"])
    with pytest.raises(ValueError, match="duplicate"):
        trade_eval.evaluate_trade(_fake_project(), OURS, ["roleB", "roleB"], ["star"], ["roleB"])


def test_overlapping_rosters_rejected():
    with pytest.raises(ValueError, match="overlap"):
        trade_eval.evaluate_trade(_fake_project(), ["star", "roleB"], ["roleB", "roleC"],
                                  ["star"], ["roleC"])


# --------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------

def test_render_text_has_table_and_summary():
    ev = trade_eval.evaluate_trade(_fake_project(), OURS, THEIRS, ["star"], ["roleB"])
    text = trade_eval.render_text(ev)
    assert "Trade: send star / receive roleB" in text
    for c in CATEGORIES:
        assert f"  {c:6s}" in text or c in text
    assert "flips to them" in text and "pts" in text
    assert "our category wins:" in text