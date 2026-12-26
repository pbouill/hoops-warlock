"""Period-aware player availability ("dynamic OUT check").

The league is weekly H2H with daily lineups, so availability must be computed
*per game-day* from a player's injury status AND expected return date -- not a
single static "is he OUT" flag. A player out until Jan 2 misses every game in a
Dec 25-27 window; a player whose return date already passed is available again.

Rules
-----
- ``Out``            -> unavailable for any game_date < expected_return_date;
                        available on/after the return date.
- ``Questionable`` / ``Day-to-Day`` / ``GTD`` / illness / load-management
                     -> ``limited`` (uncertain; caller may probability-weight or
                        assume plays -- we surface it, we don't silently drop).
- ``Probable`` / ``Active`` / no report -> ``available``.

Data sources are layered (most-recent wins): a live overlay (web/news, e.g. a
player ruled out after the DB snapshot) overrides the stale ``injury_reports``
table, which overrides "no report = healthy".
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import date, datetime

# status strings (lower-cased) -> bucket
_OUT = {"out"}
_LIMITED = {
    "questionable", "gtd", "game time decision", "day-to-day", "dtd",
    "illness", "ill", "sick", "injury management", "load management",
    "management", "left the game", "returned to play later",
}
_AVAILABLE = {
    "available", "active", "probable", "p", "prospect", "full participant",
    "participated in practice", "played through",
}


@dataclass(frozen=True)
class InjuryReport:
    status: str | None = None            # raw status string, e.g. "Out"
    injury_type: str | None = None       # e.g. "personal", "left hamstring strain"
    report_date: date | None = None
    expected_return_date: date | None = None


def _parse_date(value) -> date | None:
    if value is None:
        return None
    if isinstance(value, date):
        return value
    s = str(value).strip()
    if not s or s.lower() in {"none", "nat", ""}:
        return None
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y"):
        try:
            return datetime.strptime(s[:10], fmt).date()
        except ValueError:
            continue
    return None


def availability_for_game(report: InjuryReport | None, game_date: date) -> str:
    """Period-aware availability for one game. Returns 'out' | 'limited' | 'available'."""
    if report is None or not report.status:
        return "available"
    st = report.status.strip().lower()
    if st in _OUT:
        ret = report.expected_return_date
        # Returned before (or on) this game day -> he plays.
        if ret is not None and ret <= game_date:
            return "available"
        return "out"
    if st in _LIMITED:
        return "limited"
    if st in _AVAILABLE:
        return "available"
    # Unknown status string: be conservative but visible.
    return "limited"


def week_availability(report: InjuryReport | None, game_dates: list[date]) -> dict[date, str]:
    """Map each game date in the window -> availability bucket."""
    return {d: availability_for_game(report, d) for d in game_dates}


def latest_reports_from_db(db_path: str, slugs: list[str]) -> dict[str, InjuryReport]:
    """Most recent injury report per slug from the (possibly stale) DB table."""
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    out: dict[str, InjuryReport] = {}
    for s in slugs:
        cur.execute(
            "SELECT injury_type, injury_status, report_date, expected_return_date "
            "FROM injury_reports WHERE player_slug=? ORDER BY report_date DESC LIMIT 1",
            (s,),
        )
        row = cur.fetchone()
        if row:
            ity, st, rd, erd = row
            out[s] = InjuryReport(
                status=st, injury_type=ity,
                report_date=_parse_date(rd), expected_return_date=_parse_date(erd),
            )
    con.close()
    return out


def merge_reports(*layers: dict[str, InjuryReport]) -> dict[str, InjuryReport]:
    """Layer reports; later layers win per slug (live overlay > DB > healthy)."""
    merged: dict[str, InjuryReport] = {}
    for layer in layers:
        merged.update(layer)
    return merged


# ---------------------------------------------------------------------------
# Live ESPN feed -> roster availability
# ---------------------------------------------------------------------------

NICKNAME2ABBREV = {
    "Hawks": "ATL", "Celtics": "BOS", "Nets": "BKN", "Hornets": "CHA", "Bulls": "CHI",
    "Cavaliers": "CLE", "Mavericks": "DAL", "Nuggets": "DEN", "Pistons": "DET",
    "Warriors": "GSW", "Rockets": "HOU", "Pacers": "IND", "Clippers": "LAC",
    "Lakers": "LAL", "Grizzlies": "MEM", "Heat": "MIA", "Bucks": "MIL",
    "Timberwolves": "MIN", "Pelicans": "NOP", "Knicks": "NYK", "Thunder": "OKC",
    "Magic": "ORL", "76ers": "PHI", "Suns": "PHX", "Trail Blazers": "POR",
    "Blazers": "POR", "Kings": "SAC", "Spurs": "SAS", "Raptors": "TOR",
    "Jazz": "UTA", "Wizards": "WAS",
}


def espn_team_to_abbrev(display_name: str) -> str | None:
    """Map an ESPN team displayName ('Phoenix Suns') to our abbrev ('PHX')."""
    dn = (display_name or "").strip().lower()
    if not dn:
        return None
    for nick in sorted(NICKNAME2ABBREV, key=len, reverse=True):  # longest first
        if dn.endswith(nick.lower()):
            return NICKNAME2ABBREV[nick]
    return None


def reports_from_espn(roster, records=None) -> dict[str, InjuryReport]:
    """Period-aware availability for a roster from the LIVE ESPN injuries feed.

    roster: iterable of (slug, display_name, team_abbrev). Matching is by
    last-name + team so same-surname players on different teams never collide
    (Jaylen Brown/PHI vs Maliq Brown/SAS). A player absent from the feed is
    healthy -> no InjuryReport -> availability_for_game(None, ...) == 'available'.

    `records` may be pre-fetched (fetch_espn_injury_records) to avoid a second
    network call; an empty list means the fetch failed and the caller should
    fall back to another source.
    """
    from hoops_warlock.injury_report import fetch_espn_injury_records, parse_espn_return_date
    if records is None:
        records = fetch_espn_injury_records()

    by_key: dict[tuple[str, str], dict] = {}
    for r in records:
        ab = espn_team_to_abbrev(r.get("team", ""))
        ln = (r.get("last_name") or "").strip().lower()
        if ab and ln:
            by_key[(ln, ab.lower())] = r

    reports: dict[str, InjuryReport] = {}
    for slug, display_name, team_abbr in roster:
        last = display_name.split()[-1].strip().lower()
        r = by_key.get((last, (team_abbr or "").lower()))
        if not r:
            continue  # healthy / not designated
        ret = parse_espn_return_date(r.get("long_comment"), r.get("short_comment"))
        reports[slug] = InjuryReport(
            status=r.get("status") or None,
            injury_type=r.get("injury_type") or None,
            report_date=_parse_date(r.get("date")),
            expected_return_date=_parse_date(ret),
        )
    return reports