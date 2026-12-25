"""Tests for roster — slot structure, eligibility, and lineup validity."""

from __future__ import annotations

import pytest

from hoops_warlock.roster import (
    BENCH_SLOTS,
    IL_SLOTS,
    N_ROSTER,
    N_STARTERS,
    PF,
    PG,
    SF,
    SG,
    STARTER_SLOTS,
    C,
    Slot,
    base_positions,
    is_valid_lineup,
)


def test_slot_counts():
    assert len(STARTER_SLOTS) == N_STARTERS == 10
    assert all(s.counts for s in STARTER_SLOTS)
    assert len(BENCH_SLOTS) == 4 and not any(s.counts for s in BENCH_SLOTS)
    assert len(IL_SLOTS) == 2 and not any(s.counts for s in IL_SLOTS)
    assert N_ROSTER == 16


@pytest.mark.parametrize(
    "label,expected",
    [
        ("Guard", {PG, SG}),
        ("SG/SF", {SG, SF}),
        ("Forward", {SF, PF}),
        ("Center", {C}),
        ("Center-Forward", {C, PF}),
        ("Guard-Forward", {PG, SG, SF, PF}),
        (None, set()),
        ("", set()),
        ("Unknown-Pos", set()),
    ],
)
def test_base_positions_mapping(label, expected):
    assert base_positions(label) == frozenset(expected)


def test_slot_accepts_position_rules():
    pg = Slot("PG", frozenset({PG}), True)
    g = Slot("G", frozenset({PG, SG}), True)
    util = Slot("UTIL", frozenset(), True)
    c = Slot("C", frozenset({C}), True)

    assert pg.accepts(frozenset({PG}))
    assert not pg.accepts(frozenset({SG}))
    assert g.accepts(frozenset({PG}))
    assert g.accepts(frozenset({SG}))
    assert not g.accepts(frozenset({SF}))
    assert util.accepts(frozenset({C}))       # UTIL accepts any
    assert util.accepts(frozenset())          # even empty
    assert c.accepts(frozenset({C, PF}))      # overlap with C
    assert not c.accepts(frozenset({PF}))     # no C -> not eligible


def test_is_valid_lineup_full_and_eligible():
    # PG, SG, G(PG), SF, PF, F(SF), C, UTIL, UTIL, UTIL — all eligible
    lineup = {
        0: frozenset({PG}),
        1: frozenset({SG}),
        2: frozenset({PG, SG}),
        3: frozenset({SF}),
        4: frozenset({PF}),
        5: frozenset({SF, PF}),
        6: frozenset({C}),
        7: frozenset({C}),
        8: frozenset({PG}),
        9: frozenset({SG}),
    }
    assert is_valid_lineup(lineup)


def test_is_valid_lineup_ineligible_player_rejected():
    lineup = {
        0: frozenset({C}),   # PG slot filled by a center-only player -> invalid
        1: frozenset({SG}),
        2: frozenset({PG}),
        3: frozenset({SF}),
        4: frozenset({PF}),
        5: frozenset({SF}),
        6: frozenset({C}),
        7: frozenset({PG}),
        8: frozenset({SG}),
        9: frozenset({SF}),
    }
    assert not is_valid_lineup(lineup)


def test_is_valid_lineup_missing_slot_rejected():
    lineup = {i: frozenset({PG}) for i in range(9)}  # only 9 of 10 slots
    assert not is_valid_lineup(lineup)


def test_util_slots_accept_anything():
    # three UTIL slots can hold any positions, so a center-heavy roster still fits
    lineup = {
        0: frozenset({PG}),
        1: frozenset({SG}),
        2: frozenset({SG}),
        3: frozenset({SF}),
        4: frozenset({PF}),
        5: frozenset({PF}),
        6: frozenset({C}),
        7: frozenset({C}),
        8: frozenset({C}),
        9: frozenset({C}),
    }
    assert is_valid_lineup(lineup)