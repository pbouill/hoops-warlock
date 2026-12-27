"""Trade evaluator: project both sides of a proposed trade, report the category-win delta.

Pure decision logic -- no model/DB/network. The caller supplies a projection
callable (typically backed by ``player_projection.ProjectionContext``); this
module aggregates each side's weekly category totals before and after the move
and resolves the H2H with ``league_scoring.resolve_matchup``, so the answer
uses exactly the league's own scoring semantics: rates are sum-makes over
sum-attempts across the lineup (never player averages) and ``tov`` is
lower-is-better.

The projection callable is invoked ONCE with the union of both rosters, so a
driver can share a single projection pass across the evaluation.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from .league_scoring import (
    CATEGORIES, GameCategories, aggregate_week, resolve_matchup,
)

# slugs -> {slug: GameCategories}
Project = Callable[[Sequence[str]], Mapping[str, GameCategories]]

_US = "us"
_THEM = "them"

# resolve_matchup speaks home/away; we are always the home side here.
_SIDE = {"home": _US, "away": _THEM, "tie": "tie"}


@dataclass(frozen=True)
class CategoryDelta:
    cat: str
    our_before: float
    our_after: float
    their_before: float
    their_after: float
    winner_before: str   # 'us' | 'them' | 'tie'
    winner_after: str


@dataclass(frozen=True)
class TradeEval:
    outgoing: tuple[str, ...]     # our slugs moving to them
    incoming: tuple[str, ...]     # their slugs moving to us
    our_before: dict[str, float]
    our_after: dict[str, float]
    their_before: dict[str, float]
    their_after: dict[str, float]
    cats: tuple[CategoryDelta, ...]
    our_wins_before: int
    our_wins_after: int

    @property
    def flipped_to_us(self) -> tuple[str, ...]:
        """Categories we win after the trade that we did not win before."""
        return tuple(c.cat for c in self.cats
                     if c.winner_before != _US and c.winner_after == _US)

    @property
    def flipped_to_them(self) -> tuple[str, ...]:
        """Categories we won before but no longer win after the trade."""
        return tuple(c.cat for c in self.cats
                     if c.winner_before == _US and c.winner_after != _US)

    @property
    def win_delta(self) -> int:
        return self.our_wins_after - self.our_wins_before


def evaluate_trade(
    project: Project,
    our_slugs: Sequence[str],
    their_slugs: Sequence[str],
    outgoing: Sequence[str],
    incoming: Sequence[str],
) -> TradeEval:
    """Category-win delta for swapping ``outgoing`` (ours) for ``incoming`` (theirs).

    ``our_slugs`` / ``their_slugs`` are the full rosters BEFORE the trade.
    Raises ``ValueError`` on malformed moves (unknown or duplicated slugs,
    rosters that overlap, players missing from the projection).
    """
    ours, theirs = list(our_slugs), list(their_slugs)
    out, inc = list(outgoing), list(incoming)

    if len(set(ours)) != len(ours) or len(set(theirs)) != len(theirs):
        raise ValueError("rosters contain duplicate slugs")
    if set(ours) & set(theirs):
        raise ValueError("rosters overlap; a slug cannot be on both sides")
    if len(set(out)) != len(out) or len(set(inc)) != len(inc):
        raise ValueError("trade sides contain duplicate slugs")
    if not set(out) <= set(ours):
        raise ValueError(f"outgoing not on our roster: {sorted(set(out) - set(ours))}")
    if not set(inc) <= set(theirs):
        raise ValueError(f"incoming not on their roster: {sorted(set(inc) - set(theirs))}")

    union = sorted(set(ours) | set(theirs))
    projected = project(union)
    missing = [s for s in union if s not in projected]
    if missing:
        raise ValueError(f"projection missing players: {missing}")

    out_set, inc_set = set(out), set(inc)
    our_after_slugs = [s for s in ours if s not in out_set] + inc
    their_after_slugs = [s for s in theirs if s not in inc_set] + out

    def totals(slugs: Sequence[str]) -> dict[str, float]:
        return aggregate_week([projected[s] for s in slugs])

    our_before, our_after = totals(ours), totals(our_after_slugs)
    their_before, their_after = totals(theirs), totals(their_after_slugs)

    res_before = resolve_matchup(our_before, their_before)
    res_after = resolve_matchup(our_after, their_after)

    cats = tuple(
        CategoryDelta(
            cat=c,
            our_before=our_before[c], our_after=our_after[c],
            their_before=their_before[c], their_after=their_after[c],
            winner_before=_SIDE[res_before.winners[c]],
            winner_after=_SIDE[res_after.winners[c]],
        )
        for c in CATEGORIES
    )
    return TradeEval(
        outgoing=tuple(out), incoming=tuple(inc),
        our_before=our_before, our_after=our_after,
        their_before=their_before, their_after=their_after,
        cats=cats,
        our_wins_before=res_before.home_wins, our_wins_after=res_after.home_wins,
    )


def render_text(eval: TradeEval) -> str:
    """Category-by-category table plus the win-delta summary."""
    lines = [
        f"Trade: send {', '.join(eval.outgoing) or '(nothing)'} / "
        f"receive {', '.join(eval.incoming) or '(nothing)'}",
        "",
        f"  {'cat':6s} {'OURS':>17s} {'THEM':>17s}  winner",
    ]
    for c in eval.cats:
        ours = f"{c.our_before:.1f} -> {c.our_after:.1f}"
        theirs = f"{c.their_before:.1f} -> {c.their_after:.1f}"
        if c.cat in ("fg_pct", "ft_pct"):
            ours = f"{c.our_before*100:.1f}% -> {c.our_after*100:.1f}%"
            theirs = f"{c.their_before*100:.1f}% -> {c.their_after*100:.1f}%"
        mark = ""
        if c.winner_before != c.winner_after:
            mark = "  <-- flips to us" if c.winner_after == _US else "  <-- flips to them"
        lines.append(f"  {c.cat:6s} {ours:>17s} {theirs:>17s}  "
                     f"{c.winner_before} -> {c.winner_after}{mark}")
    lines.append("")
    lines.append(
        f"  our category wins: {eval.our_wins_before} -> {eval.our_wins_after} "
        f"(delta {eval.win_delta:+d})")
    if eval.flipped_to_us:
        lines.append(f"  flips to us: {', '.join(eval.flipped_to_us)}")
    if eval.flipped_to_them:
        lines.append(f"  flips to them: {', '.join(eval.flipped_to_them)}")
    return "\n".join(lines)