"""Roster structure and daily-lineup constraints for the league.

Slot layout (from the league's Yahoo lineup screen — see docs/league_rules.md):

    Starters (10, count toward the weekly matchup):
        PG, SG, G, SF, PF, F, C, UTIL, UTIL, UTIL
    Bench (4, rostered but inert):
        BN x4
    IL (2, injured stash, inert):
        IL x2

Position eligibility (Yahoo standard): PG->PG, SG->SG, G->PG/SG, SF->SF, PF->PF,
F->SF/PF, C->C, UTIL->any.

Our player data carries Kaggle-style position labels (Guard, Guard-Forward,
Center-Forward, SG/SF, ...); :func:`base_positions` approximates the mapping onto
Yahoo's five base positions. Yahoo derives eligibility from actual positional
minutes, so this is an approximation — acceptable for a *fair* model-vs-naive
comparison (identical constraints on both sides); refine if exact eligibility
matters.

Note: data fetching (roster / stats / schedules from the DB or Yahoo) will live
here too once sources are available — Yahoo is currently 403-gated and the DB
league tables are empty, so this module provides the pure constraint logic first.
"""

from __future__ import annotations

from dataclasses import dataclass

# Yahoo base positions.
PG, SG, SF, PF, C = "PG", "SG", "SF", "PF", "C"

# Kaggle-style label -> set of Yahoo base positions (approximate mapping).
_POSITION_MAP: dict[str, frozenset[str]] = {
    "Guard": frozenset({PG, SG}),
    "SG/SF": frozenset({SG, SF}),
    "Forward": frozenset({SF, PF}),
    "Center": frozenset({C}),
    "Center-Forward": frozenset({C, PF}),
    "Forward-Center": frozenset({PF, C}),
    "Guard-Forward": frozenset({PG, SG, SF, PF}),
    "Forward-Guard": frozenset({PG, SG, SF, PF}),
}


def base_positions(pos_label: str | None) -> frozenset[str]:
    """Map a Kaggle-style position label to Yahoo base positions (approximate).

    Unknown/missing labels yield an empty set (eligible for nothing but the
    any-position slots — UTIL / BN / IL).
    """
    if not pos_label:
        return frozenset()
    return _POSITION_MAP.get(pos_label.strip(), frozenset())


@dataclass(frozen=True)
class Slot:
    """One roster slot.

    ``eligible`` is the set of base positions accepted; an empty frozenset means
    "any position" (UTIL / BN / IL). ``counts`` marks whether filling this slot
    accumulates stats toward the weekly matchup (starters only).
    """

    name: str
    eligible: frozenset[str]
    counts: bool

    def accepts(self, positions: frozenset[str]) -> bool:
        """Can a player with these base positions fill this slot?"""
        if not self.eligible:  # UTIL / BN / IL accept any position
            return True
        return bool(self.eligible & positions)


# 10 starting slots — these count toward the weekly matchup.
STARTER_SLOTS: tuple[Slot, ...] = (
    Slot("PG", frozenset({PG}), True),
    Slot("SG", frozenset({SG}), True),
    Slot("G", frozenset({PG, SG}), True),
    Slot("SF", frozenset({SF}), True),
    Slot("PF", frozenset({PF}), True),
    Slot("F", frozenset({SF, PF}), True),
    Slot("C", frozenset({C}), True),
    Slot("UTIL", frozenset(), True),
    Slot("UTIL", frozenset(), True),
    Slot("UTIL", frozenset(), True),
)

# 4 bench slots — rostered, do not count.
BENCH_SLOTS: tuple[Slot, ...] = (Slot("BN", frozenset(), False),) * 4

# 2 IL slots — injured players only, do not count.
IL_SLOTS: tuple[Slot, ...] = (Slot("IL", frozenset(), False),) * 2

ALL_SLOTS: tuple[Slot, ...] = STARTER_SLOTS + BENCH_SLOTS + IL_SLOTS

N_STARTERS = len(STARTER_SLOTS)  # 10
N_BENCH = len(BENCH_SLOTS)       # 4
N_IL = len(IL_SLOTS)             # 2
N_ROSTER = len(ALL_SLOTS)        # 16


def is_valid_lineup(starter_positions: dict[int, frozenset[str]]) -> bool:
    """Check a proposed daily lineup.

    ``starter_positions`` maps each starter-slot index (0..N_STARTERS-1) to that
    player's base positions. Valid iff every starter slot is filled by an eligible
    player.
    """
    if set(starter_positions) != set(range(N_STARTERS)):
        return False
    return all(
        slot.accepts(starter_positions[i]) for i, slot in enumerate(STARTER_SLOTS)
    )