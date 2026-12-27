"""Tests for the pre-game availability report (roster + pool + window -> per-day table)."""
from __future__ import annotations

import sqlite3
from datetime import date

from hoops_warlock import availability_report as ar
from hoops_warlock import weekly
from hoops_warlock.availability import InjuryReport

# Fri: SAC @ LAL ... wait -- (date, away, home): Fri SAC home vs LAL.
GAMES = [
    (date(2026, 12, 25), "SAC", "LAL"),   # Fri: SAC home, LAL away
    (date(2026, 12, 26), "SAC", "DEN"),   # Sat: SAC home, DEN away
    (date(2026, 12, 27), "LAL", "SAC"),   # Sun: LAL home, SAC away
]
ROSTER = [
    ("a1", "Alpha One", "SAC"),    # plays Fri + Sat + Sun
    ("b2", "Bravo Two", "LAL"),    # plays Fri + Sun
    ("c3", "Charlie Three", "DEN"),  # plays Sat only
]
POOL = [
    ("p1", "Pool One", "SAC"),     # plays all three days
    ("p2", "Pool Two", "BOS"),     # no games in window -> dnp always
]


def _espn_record(last_name: str, team: str, status: str, **kw) -> dict:
    rec = {"team": team, "last_name": last_name, "status": status,
           "injury_type": kw.get("injury_type", ""), "date": kw.get("date", "2026-12-25"),
           "long_comment": kw.get("long_comment", ""), "short_comment": ""}
    return rec


def _status(report: ar.AvailabilityReport, side: str, slug: str, day: date) -> str:
    for d in report.days:
        if d.game_date == day:
            for r in (d.roster if side == "roster" else d.pool):
                if r.slug == slug:
                    return r.status
    raise AssertionError(f"{slug} not found on {day}")


# --------------------------------------------------------------------------
# build_availability_report
# --------------------------------------------------------------------------

def test_period_aware_out_and_return_mid_window():
    # a1 out until Dec 26 -> OUT Friday, available on/after the return date.
    records = [_espn_record("One", "Sacramento Kings", "Out",
                            injury_type="knee", long_comment="expected back December 26")]
    report = ar.build_availability_report(ROSTER, POOL, GAMES, records=records)
    assert report.source == "live"
    assert _status(report, "roster", "a1", date(2026, 12, 25)) == weekly.OUT
    assert _status(report, "roster", "a1", date(2026, 12, 26)) == weekly.PLAYING


def test_healthy_absent_from_feed_is_available():
    records = [_espn_record("One", "Sacramento Kings", "Questionable")]
    report = ar.build_availability_report(ROSTER, POOL, GAMES, records=records)
    assert _status(report, "roster", "b2", date(2026, 12, 25)) == weekly.PLAYING
    assert _status(report, "roster", "a1", date(2026, 12, 25)) == weekly.LIMITED


def test_no_game_that_day_is_dnp_not_out():
    report = ar.build_availability_report(ROSTER, POOL, GAMES, records=[])
    # p2 (BOS) has no games in the window at all.
    assert all(_status(report, "pool", "p2", d) == weekly.DNP for d in report.window)
    # c3 (DEN) only plays Saturday.
    assert _status(report, "roster", "c3", date(2026, 12, 25)) == weekly.DNP
    assert _status(report, "roster", "c3", date(2026, 12, 26)) == weekly.PLAYING


def test_feed_failure_falls_back_to_overlay_and_db(tmp_path):
    db = tmp_path / "app.db"
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE injury_reports (player_slug TEXT, injury_type TEXT, "
        "injury_status TEXT, report_date TEXT, expected_return_date TEXT)")
    con.execute(
        "INSERT INTO injury_reports VALUES ('b2', 'ankle', 'Out', '2026-12-20', '2027-01-10')")
    con.commit()
    con.close()

    overlay = {"a1": InjuryReport(status="Out", injury_type="personal",
                                  expected_return_date=date(2027, 1, 2))}
    report = ar.build_availability_report(
        ROSTER, POOL, GAMES, records=[], db_path=str(db), overlay=overlay)
    assert report.source == "fallback"
    assert _status(report, "roster", "a1", date(2026, 12, 25)) == weekly.OUT
    assert _status(report, "roster", "b2", date(2026, 12, 25)) == weekly.OUT


def test_db_not_consulted_when_feed_is_live(tmp_path):
    db = tmp_path / "app.db"
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE injury_reports (player_slug TEXT, injury_type TEXT, "
        "injury_status TEXT, report_date TEXT, expected_return_date TEXT)")
    con.execute(
        "INSERT INTO injury_reports VALUES ('b2', 'ankle', 'Out', '2026-12-20', '2027-01-10')")
    con.commit()
    con.close()

    report = ar.build_availability_report(
        ROSTER, POOL, GAMES, records=[], db_path=str(db))
    # empty feed + db row -> fallback path uses the db
    assert report.source == "fallback"
    assert _status(report, "roster", "b2", date(2026, 12, 25)) == weekly.OUT

    # live feed present -> the stale db row is ignored entirely
    live = ar.build_availability_report(
        ROSTER, POOL, GAMES, records=[_espn_record("Two", "Los Angeles Lakers", "GTD")],
        db_path=str(db))
    assert live.source == "live"
    assert _status(live, "roster", "b2", date(2026, 12, 25)) == weekly.LIMITED


def test_pool_side_is_reported_separately():
    records = [_espn_record("One", "Sacramento Kings", "Out")]
    report = ar.build_availability_report(ROSTER, POOL, GAMES, records=records)
    # last-name matching is scoped per side; p1 (also 'One') is OUT too
    assert _status(report, "pool", "p1", date(2026, 12, 25)) == weekly.OUT
    day = report.days[0]
    assert day.counts("roster")[weekly.OUT] == 1
    assert day.counts("pool")[weekly.OUT] == 1


def test_window_is_sorted_and_deduplicated():
    shuffled = [GAMES[2], GAMES[0], GAMES[1], GAMES[0]]
    report = ar.build_availability_report(ROSTER, POOL, shuffled, records=[])
    assert report.window == (date(2026, 12, 25), date(2026, 12, 26), date(2026, 12, 27))
    assert len(report.days) == 3


def test_rows_sorted_out_first():
    records = [
        _espn_record("Two", "Los Angeles Lakers", "Out", injury_type="leg"),
        _espn_record("Three", "Denver Nuggets", "Questionable"),
    ]
    report = ar.build_availability_report(ROSTER, POOL, GAMES, records=records)
    fri = next(d for d in report.days if d.game_date == date(2026, 12, 25))
    statuses = [r.status for r in fri.roster]
    assert statuses == sorted(statuses, key=lambda s: ar._STATUS_ORDER[s])
    assert statuses[0] == weekly.OUT


# --------------------------------------------------------------------------
# render_text
# --------------------------------------------------------------------------

def test_render_text_lists_buckets_and_counts_dnp():
    records = [_espn_record("One", "Sacramento Kings", "Out", injury_type="knee")]
    report = ar.build_availability_report(ROSTER, POOL, GAMES, records=records)
    text = ar.render_text(report)
    assert "Availability report 2026-12-25 .. 2026-12-27 (source: live)" in text
    assert "--- 2026-12-25 ---" in text
    assert "out (1): a1 Alpha One [SAC] (knee)" in text
    assert "dnp (1)" in text          # p2 has no games
    assert "ROSTER" in text and "POOL" in text


def test_render_text_empty_window():
    report = ar.build_availability_report(ROSTER, POOL, [], records=[])
    text = ar.render_text(report)
    assert "no games in window" in text
    assert report.days == ()