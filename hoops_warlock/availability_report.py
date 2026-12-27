"""Pre-game availability report: roster + opponent pool + date window -> per-day table.

``weekly`` answers "is player X available on day D?" one question at a time.
This module is the reporting layer on top of it: one call takes a roster, an
opponent pool and a window of game dates and produces the per-day
out/limited/available table for BOTH sides -- the artifact the weekly digest
and pre-game checks consume (the table the matchup driver used to print
inline).

Layering follows ``weekly.build_reports``: the live ESPN feed is the source of
truth; ``db_path`` (the stale ``injury_reports`` table) and ``overlay`` (known
critical OUTs) are only consulted when the feed fails. A player absent from
the feed is healthy. A player whose team has no game on a given day is
``dnp``, never out.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date

from . import weekly
from .availability import InjuryReport, latest_reports_from_db, merge_reports

# (game_date, away abbrev, home abbrev)
Game = tuple[date, str, str]
# (slug, display_name, team abbrev)
Player = tuple[str, str, str]

# Report rows are ordered by severity so OUTs surface first.
_STATUS_ORDER = {weekly.OUT: 0, weekly.LIMITED: 1, weekly.PLAYING: 2, weekly.DNP: 3}


@dataclass(frozen=True)
class PlayerDayStatus:
    slug: str
    name: str
    team: str                      # abbrev, as supplied by the caller
    status: str                    # weekly.PLAYING | LIMITED | OUT | DNP
    injury_type: str | None = None
    expected_return: date | None = None


@dataclass(frozen=True)
class DayAvailability:
    game_date: date
    roster: tuple[PlayerDayStatus, ...]
    pool: tuple[PlayerDayStatus, ...]

    def counts(self, side: str = "roster") -> dict[str, int]:
        """Status -> count for one side ('roster' or 'pool')."""
        rows = self.roster if side == "roster" else self.pool
        out: dict[str, int] = {}
        for r in rows:
            out[r.status] = out.get(r.status, 0) + 1
        return out


@dataclass(frozen=True)
class AvailabilityReport:
    window: tuple[date, ...]       # sorted, deduplicated game dates
    days: tuple[DayAvailability, ...]
    source: str                    # "live" | "fallback"


def _team_schedule(
    games: Sequence[Game],
) -> tuple[dict[str, dict[str, str]], dict[str, date]]:
    """games -> (team -> {day label: opponent}, day label -> date). Day label = ISO date."""
    team_sched: dict[str, dict[str, str]] = {}
    day_dates: dict[str, date] = {}
    for d, away, home in games:
        label = d.isoformat()
        day_dates[label] = d
        team_sched.setdefault(away, {})[label] = home
        team_sched.setdefault(home, {})[label] = away
    return team_sched, day_dates


def _day_rows(
    players: Sequence[Player],
    label: str,
    team_sched: Mapping[str, Mapping[str, str]],
    day_dates: Mapping[str, date],
    reports: Mapping[str, InjuryReport],
) -> tuple[PlayerDayStatus, ...]:
    rows: list[PlayerDayStatus] = []
    for slug, name, team in players:
        sched = {slug: team_sched.get(team, {})}
        status = weekly.playing_status(slug, label, sched, day_dates, reports)
        rep = reports.get(slug)
        rows.append(PlayerDayStatus(
            slug=slug, name=name, team=team, status=status,
            injury_type=rep.injury_type if rep else None,
            expected_return=rep.expected_return_date if rep else None,
        ))
    rows.sort(key=lambda r: (_STATUS_ORDER.get(r.status, 9), r.name.lower()))
    return tuple(rows)


def build_availability_report(
    roster: Iterable[Player],
    pool: Iterable[Player] = (),
    games: Sequence[Game] = (),
    records: Sequence[dict] | None = None,
    db_path: str | None = None,
    overlay: Mapping[str, InjuryReport] | None = None,
) -> AvailabilityReport:
    """Per-day out/limited/available table for ``roster`` and ``pool``.

    ``records`` may be pre-fetched (one fetch, many calls); ``None`` fetches
    the live ESPN feed once here. When the feed fails (empty), ``db_path`` and
    ``overlay`` reports are merged as the fallback layer (overlay wins).
    """
    roster_rows = list(roster)
    pool_rows = list(pool)
    all_slugs = [s for s, _n, _t in roster_rows + pool_rows]

    if records is None:
        from .injury_report import fetch_espn_injury_records
        records = fetch_espn_injury_records()

    fallback: dict[str, InjuryReport] = {}
    if not records and db_path:
        fallback = latest_reports_from_db(db_path, all_slugs)
    fallback = merge_reports(fallback, dict(overlay or {}))

    team_sched, day_dates = _team_schedule(games)
    reports = weekly.build_reports(roster_rows, records, fallback)
    pool_reports = weekly.build_reports(pool_rows, records, fallback) if pool_rows else {}

    window = tuple(sorted({d for d, _a, _h in games}))
    days = tuple(
        DayAvailability(
            game_date=d,
            roster=_day_rows(roster_rows, d.isoformat(), team_sched, day_dates, reports),
            pool=_day_rows(pool_rows, d.isoformat(), team_sched, day_dates, pool_reports),
        )
        for d in window
    )
    return AvailabilityReport(
        window=window, days=days, source="live" if records else "fallback")


def _fmt_row(r: PlayerDayStatus) -> str:
    s = f"{r.slug} {r.name} [{r.team}]"
    if r.status == weekly.OUT and (r.injury_type or r.expected_return):
        bits = []
        if r.injury_type:
            bits.append(r.injury_type)
        if r.expected_return:
            bits.append(f"ret {r.expected_return.isoformat()}")
        s += f" ({'; '.join(bits)})"
    return s


def render_text(report: AvailabilityReport) -> str:
    """Compact per-day table: out/limited/available listed by status, DNP counted."""
    lines: list[str] = []
    if report.window:
        lines.append(
            f"Availability report {report.window[0].isoformat()} .. "
            f"{report.window[-1].isoformat()} (source: {report.source})")
    else:
        lines.append(f"Availability report (no games in window; source: {report.source})")
    for day in report.days:
        lines.append("")
        lines.append(f"--- {day.game_date.isoformat()} ---")
        for label, rows in (("ROSTER", day.roster), ("POOL", day.pool)):
            if not rows:
                continue
            lines.append(f"  {label}")
            for status, word in (
                (weekly.OUT, "out"), (weekly.LIMITED, "limited"), (weekly.PLAYING, "available"),
            ):
                group = [r for r in rows if r.status == status]
                if group:
                    lines.append(
                        f"    {word} ({len(group)}): " + ", ".join(_fmt_row(r) for r in group))
            dnp = sum(1 for r in rows if r.status == weekly.DNP)
            if dnp:
                lines.append(f"    dnp ({dnp})")
    return "\n".join(lines)