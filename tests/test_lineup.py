"""Tests for lineup value, slot assignment, and equivalent-opponent sampling."""

from __future__ import annotations

import pytest

from hoops_warlock.league_scoring import GameCategories
from hoops_warlock.lineup import (
    ANY_POSITIONS,
    REF,
    OpponentDraw,
    assign_slots,
    lineup_value,
    positions_from_label,
    sample_opponent,
)
from hoops_warlock.roster import N_STARTERS, PF, PG, SF, SG, STARTER_SLOTS, C


def cats(**kw: float) -> GameCategories:
    """A GameCategories from a subset of the 10 categories (rest zero)."""
    base = {"pts": 0.0, "reb": 0.0, "ast": 0.0, "stl": 0.0, "blk": 0.0,
            "3pm": 0.0, "td": 0.0, "tov": 0.0, "fg_pct": 0.0, "ft_pct": 0.0}
    base.update(kw)
    return GameCategories(
        pts=base["pts"], reb=base["reb"], ast=base["ast"], stl=base["stl"],
        blk=base["blk"], three_pm=base["3pm"], td=base["td"], tov=base["tov"],
        fg_pct=base["fg_pct"], ft_pct=base["ft_pct"],
        fgm=0.0, fga=0.0, ftm=0.0, fta=0.0,
    )


# --------------------------------------------------------------------------
# value
# --------------------------------------------------------------------------

def test_reference_player_scores_eight():
    # 9 categories at their reference line = +1.0 each; tov subtracts its 1.0
    assert lineup_value(cats(**REF).as_dict()) == pytest.approx(8.0)


def test_tov_is_subtracted():
    low = lineup_value(cats(pts=20.0, tov=1.0))
    high = lineup_value(cats(pts=20.0, tov=8.0))
    assert low > high


def test_accepts_categories_object_or_dict():
    c = cats(pts=30.0)
    assert lineup_value(c) == lineup_value(c.as_dict())


def test_positions_from_label_known_and_unknown():
    assert positions_from_label("Guard") == frozenset({PG, SG})
    assert positions_from_label("Center-Forward") == frozenset({SF, PF, C})
    assert positions_from_label(None) == ANY_POSITIONS
    assert positions_from_label("Nonsense") == ANY_POSITIONS


# --------------------------------------------------------------------------
# assignment
# --------------------------------------------------------------------------

def _pos_of(label: str):
    return lambda slug: positions_from_label(label)


def test_empty_candidates_is_valid_and_empty():
    assign, valid, total = assign_slots([], _pos_of("Guard"), lambda s: 1.0)
    assert assign == {} and valid and total == 0.0


def test_fills_all_slots_when_eligibility_is_sufficient():
    # 4 guards + 4 forwards + 2 centers + 6 utility -> enough for 10 legal starters
    labels = ["Guard"] * 4 + ["Forward"] * 4 + ["Center"] * 2 + ["Guard-Forward"] * 6
    cands = [f"p{i:02d}" for i in range(len(labels))]
    pos = dict(zip(cands, labels))
    assign, valid, _total = assign_slots(
        cands, lambda s: positions_from_label(pos[s]), lambda s: float(len(pos[s]))
    )
    assert valid
    assert len(assign) == N_STARTERS
    # each starter is eligible for the slot it took
    for j, slug in assign.items():
        slot = STARTER_SLOTS[j]
        assert slot.accepts(frozenset(positions_from_label(pos[slug])))


def test_center_only_crowd_cannot_fill_guard_slots():
    cands = [f"c{i}" for i in range(12)]
    pos = {c: "Center" for c in cands}
    assign, valid, _ = assign_slots(cands, lambda s: positions_from_label(pos[s]), lambda s: 1.0)
    # 12 centers can only legally fill C + the three UTIL slots
    assert not valid
    assert len(assign) == 4
    assert set(assign) == {6, 7, 8, 9}


def test_too_few_candidates_is_invalid():
    cands = ["g1", "g2"]
    assign, valid, _ = assign_slots(cands, lambda s: positions_from_label("Guard"), lambda s: 1.0)
    assert not valid
    assert len(assign) < N_STARTERS


def test_drops_lowest_value_candidates_when_overfull():
    cands = [f"p{i}" for i in range(20)]
    value = {s: float(i) for i, s in enumerate(cands)}
    # any-position candidates are eligible for every slot, so the 10 best win
    assign, valid, total = assign_slots(cands, lambda s: ANY_POSITIONS, value.__getitem__)
    assert valid and len(assign) == N_STARTERS
    assert set(assign.values()) == set(cands[-10:])
    assert total == pytest.approx(sum(value[s] for s in cands[-10:]))


# --------------------------------------------------------------------------
# equivalent-opponent sampling
# --------------------------------------------------------------------------

_POOL = [f"pool{i:03d}" for i in range(40)]
# a spread of PPG values so the top-10 sums vary across draws
_PPG = {s: 5.0 + (i * 7 % 25) for i, s in enumerate(_POOL)}
_POS = {s: ("Center" if i % 9 == 0 else "Guard-Forward") for i, s in enumerate(_POOL)}


def _proj():
    return {s: cats(pts=_PPG[s]) for s in _POOL}


def test_sample_opponent_is_deterministic_and_legal():
    proj = _proj()
    a = sample_opponent(proj, _POOL, target=150.0, seed=7,
                        pos_of=lambda s: positions_from_label(_POS[s]))
    b = sample_opponent(proj, _POOL, target=150.0, seed=7,
                        pos_of=lambda s: positions_from_label(_POS[s]))
    assert isinstance(a, OpponentDraw)
    assert a.draw == b.draw and a.total == b.total
    assert len(a.draw) == 16
    assert len(a.assign) == N_STARTERS
    top10 = sorted((_PPG[s] for s in a.draw), reverse=True)[:10]
    assert abs(sum(top10) - 150.0) == pytest.approx(a.delta)


def test_sample_opponent_raises_when_no_legal_draw():
    # only two candidates -> cannot field 10 starters
    tiny = _POOL[:2]
    with pytest.raises(RuntimeError):
        sample_opponent(_proj(), tiny, target=150.0, seed=1, n_draws=5, n_check=5,
                        pos_of=lambda s: positions_from_label(_POS[s]))
