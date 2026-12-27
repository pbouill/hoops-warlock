"""Daily-lineup value, slot assignment, and equivalent-opponent sampling.

Pure logic over projections: no model, no DB, no network. Weekly drivers feed in
projected :class:`~hoops_warlock.league_scoring.GameCategories` (or any
``dict``-like of the 10 league categories) and get back lineups, so the value
function and the assignment rules live in exactly one place.

The value model is deliberately simple and equal-weight: each category is divided
by a reference "strong contributor" line, so a player at the reference line in
every category scores 8.0 (nine categories add 1.0 each, ``tov`` subtracts 1.0).
It ranks players; it does not claim to predict weekly category wins.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .league_scoring import GameCategories
from .roster import PF, PG, SF, SG, STARTER_SLOTS, C, Slot, is_valid_lineup

# Reference per-game line for a strong contributor -> equal-weight normalization.
REF: dict[str, float] = {
    "pts": 25.0, "reb": 10.0, "ast": 8.0, "stl": 2.0, "blk": 2.0,
    "3pm": 3.0, "td": 0.2, "tov": 5.0, "fg_pct": 0.5, "ft_pct": 0.85,
}

# Kaggle-style position label -> Yahoo base positions, as the cohort metadata
# carries it. Broader than ``roster._POSITION_MAP`` (Center-Forward can play SF
# there, per Yahoo eligibility derived from positional minutes); unknown labels
# fall back to "any position" so a missing label never silently benches a player.
LABEL_TO_POSITIONS: dict[str, frozenset[str]] = {
    "Guard": frozenset({PG, SG}),
    "Forward": frozenset({SF, PF}),
    "Center": frozenset({C}),
    "Guard-Forward": frozenset({PG, SG, SF, PF}),
    "Forward-Guard": frozenset({PG, SG, SF, PF}),
    "Forward-Center": frozenset({SF, PF, C}),
    "Center-Forward": frozenset({SF, PF, C}),
    "SG/SF": frozenset({SG, SF}),
}

ANY_POSITIONS: frozenset[str] = frozenset({PG, SG, SF, PF, C})

_NEG = -1e9  # blocked (player, slot) cell; far below any real value


def positions_from_label(label: object) -> frozenset[str]:
    """Map a cohort position label to Yahoo base positions (unknown -> any)."""
    return LABEL_TO_POSITIONS.get(str(label).strip(), ANY_POSITIONS)


def lineup_value(categories: Mapping[str, float] | GameCategories,
                 ref: Mapping[str, float] = REF) -> float:
    """Equal-weight normalized category value for one player-game.

    ``tov`` is subtracted (fewer turnovers is better). ``categories`` may be a
    :class:`GameCategories` or its ``as_dict()`` form.
    """
    d = categories.as_dict() if isinstance(categories, GameCategories) else categories
    return (
        d["pts"] / ref["pts"] + d["reb"] / ref["reb"] + d["ast"] / ref["ast"]
        + d["stl"] / ref["stl"] + d["blk"] / ref["blk"] + d["3pm"] / ref["3pm"]
        + d["td"] / ref["td"] - d["tov"] / ref["tov"]
        + d["fg_pct"] / ref["fg_pct"] + d["ft_pct"] / ref["ft_pct"]
    )


def _greedy_assign(
    cands: Sequence[str],
    pos_of: Callable[[str], Iterable[str]],
    value_of: Callable[[str], float],
    slots: Sequence[Slot],
) -> dict[int, str]:
    """Fallback when scipy is unavailable: highest value first, each slot in order."""
    used: set[str] = set()
    assign: dict[int, str] = {}
    order = sorted(cands, key=lambda s: -value_of(s))
    for j, slot in enumerate(slots):
        for s in order:
            if s not in used and slot.accepts(frozenset(pos_of(s))):
                assign[j] = s
                used.add(s)
                break
    return assign


def assign_slots(
    cands: Iterable[str],
    pos_of: Callable[[str], Iterable[str]],
    value_of: Callable[[str], float],
    slots: Sequence[Slot] = STARTER_SLOTS,
) -> tuple[dict[int, str], bool, float]:
    """Eligibility-legal assignment of candidate slugs to ``slots``.

    Maximises total ``value_of`` over legal (player, slot) pairs. With more
    candidates than slots the lowest-value extras are left out; with fewer, the
    open slots stay empty and the lineup is invalid (``is_valid_lineup``).

    Returns ``(assign, valid, total)`` where ``assign`` maps slot index -> slug.
    """
    cand_list = list(cands)
    if not cand_list:
        return {}, True, 0.0

    n = len(cand_list)
    values = np.full((n, len(slots)), _NEG)
    for i, s in enumerate(cand_list):
        fp = frozenset(pos_of(s))
        for j, slot in enumerate(slots):
            if slot.accepts(fp):
                values[i, j] = value_of(s)

    try:
        from scipy.optimize import linear_sum_assignment

        ri, ci = linear_sum_assignment(-values)
        assign = {
            int(j): cand_list[int(i)]
            for i, j in zip(ri, ci)
            if values[int(i), int(j)] > _NEG / 2
        }
    except ImportError:  # pragma: no cover - scipy is a hard dependency in practice
        assign = _greedy_assign(cand_list, pos_of, value_of, slots)

    positions = {j: frozenset(pos_of(s)) for j, s in assign.items()}
    valid = is_valid_lineup(positions)
    total = sum(value_of(s) for s in assign.values())
    return assign, valid, total


@dataclass(frozen=True)
class OpponentDraw:
    """One sampled opponent: the 16-man pool, its legal top-10, and the fit."""

    draw: tuple[str, ...]
    assign: dict[int, str]
    total: float        # sum of the starters' PPG (the equivalence measure)
    delta: float        # |total - target|


def sample_opponent(
    proj: Mapping[str, GameCategories],
    pool: Sequence[str],
    *,
    target: float,
    pos_of: Callable[[str], Iterable[str]],
    seed: int = 1234,
    n_draws: int = 4000,
    n_check: int = 60,
    roster_size: int = 16,
    slots: Sequence[Slot] = STARTER_SLOTS,
) -> OpponentDraw:
    """Sample a random ``roster_size`` draw whose legal top-10 PPG hits ``target``.

    Draws are scored by ``|sum(top-10 PPG) - target|``; the closest ``n_check``
    draws are then walked in order until one fields an eligibility-legal lineup.
    ``target`` is the benchmark strength (e.g. our own top-10 PPG total) — the
    draw is "random-equivalent", not a copy of a real opponent. ``proj`` must
    cover every slug in ``pool``.
    """
    if len(pool) < roster_size:
        raise RuntimeError(f"pool of {len(pool)} cannot field a {roster_size}-man draw")
    ppg = {s: proj[s].as_dict()["pts"] for s in pool}
    rng = np.random.default_rng(seed)
    scored: list[tuple[float, list[str]]] = []
    for _ in range(n_draws):
        draw = list(rng.choice(pool, size=roster_size, replace=False))
        top10 = sorted((ppg[s] for s in draw), reverse=True)[:10]
        scored.append((abs(sum(top10) - target), draw))
    scored.sort(key=lambda x: x[0])
    for delta, draw in scored[:n_check]:
        assign, valid, total = assign_slots(draw, pos_of, ppg.__getitem__, slots)
        if valid and len(assign) == len(slots):
            return OpponentDraw(draw=tuple(draw), assign=assign, total=total, delta=delta)
    raise RuntimeError(f"no legal equivalent draw found in {n_check} closest of {n_draws}")
