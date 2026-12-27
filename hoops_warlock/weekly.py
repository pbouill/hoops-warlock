"""Weekly availability plumbing shared by the projection drivers.

The weekly workflow needs one thing from availability: for each game-day, who is
playing, who is limited (questionable/day-to-day -- assume he plays, flagged),
and who is ruled OUT. That decision has three inputs:

- the **schedule** (a player with no game that day is a DNP, not an OUT),
- an **injury report** per player (period-aware: an OUT player returns on/after
  ``expected_return_date`` -- see :mod:`hoops_warlock.availability`),
- the **report source** layering: the live ESPN feed is the source of truth; a
  caller-supplied overlay is only a last-resort safety net for the critical OUTs
  so a failed fetch never re-starts an out player.

Layer order is deliberately live-feed-first. The ``injury_reports`` DB table is
stale (and carries bogus inferred rows), so drivers that want it must pass it in
explicitly via ``fallback`` -- there is no silent DB fallback here.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import date

from .availability import InjuryReport, availability_for_game, reports_from_espn

# Status buckets surfaced to the drivers.
PLAYING = "playing"
LIMITED = "limited"
OUT = "out"
DNP = "dnp"          # no game scheduled that day

Schedule = Mapping[str, Mapping[str, str]]   # slug -> {day label: opponent}
DayDates = Mapping[str, date]                # day label -> calendar date


def build_reports(
    roster: Iterable[tuple[str, str, str]],
    records: Sequence[dict] | None = None,
    fallback: Mapping[str, InjuryReport] | None = None,
) -> dict[str, InjuryReport]:
    """Injury reports for ``roster`` from the live ESPN feed, else ``fallback``.

    ``roster`` is ``(slug, display_name, team_abbrev)`` triples. ``records`` may be
    pre-fetched (one fetch, many rosters); when it is ``None`` the feed is fetched
    here. An empty/None fetch means the feed failed and the caller's ``fallback``
    overlay (critical OUTs only) is used instead. A player absent from the feed is
    healthy -> no report -> :func:`availability_for_game` returns 'available'.
    """
    if records is None:
        from .injury_report import fetch_espn_injury_records

        records = fetch_espn_injury_records()
    if records:
        return reports_from_espn(roster, records)
    return dict(fallback or {})


def playing_status(
    slug: str,
    day: str,
    schedule: Schedule,
    day_dates: DayDates,
    reports: Mapping[str, InjuryReport],
) -> str:
    """'playing' | 'limited' | 'out' | 'dnp' for one player on one game-day."""
    if day not in schedule.get(slug, {}):
        return DNP
    bucket = availability_for_game(reports.get(slug), day_dates[day])
    return {"out": OUT, "limited": LIMITED, "available": PLAYING}[bucket]


def available_playing(
    slugs: Iterable[str],
    day: str,
    schedule: Schedule,
    day_dates: DayDates,
    reports: Mapping[str, InjuryReport],
) -> list[str]:
    """Slugs with a game on ``day`` who are not ruled OUT (limited counts as playing)."""
    playing = (PLAYING, LIMITED)
    return [s for s in slugs if playing_status(s, day, schedule, day_dates, reports) in playing]
