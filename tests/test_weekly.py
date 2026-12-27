"""Tests for the weekly availability plumbing (schedule x reports x day)."""

from __future__ import annotations

from datetime import date

from hoops_warlock import weekly
from hoops_warlock.availability import InjuryReport

DAY_DATES = {"Fri": date(2026, 12, 25), "Sat": date(2026, 12, 26), "Sun": date(2026, 12, 27)}
# slug -> {day: opponent}
SCHEDULE = {
    "a": {"Fri": "BOS", "Sun": "CHA"},   # Fri + Sun
    "b": {"Sat": "MIA"},                 # Sat only
    "c": {"Fri": "LAL", "Sat": "LAC", "Sun": "MEM"},
}

OUT_REPORT = InjuryReport(status="Out", injury_type="knee", expected_return_date=None)


# --------------------------------------------------------------------------
# build_reports (source layering, no network)
# --------------------------------------------------------------------------

def test_live_records_win_over_fallback():
    records = [{
        "team": "Phoenix Suns", "last_name": "Booker", "status": "Questionable",
        "injury_type": "illness", "date": "2026-12-26",
        "long_comment": "", "short_comment": "",
    }]
    fallback = {"bookerd01": OUT_REPORT}
    reports = weekly.build_reports(
        [("bookerd01", "Devin Booker", "PHX")], records=records, fallback=fallback
    )
    assert set(reports) == {"bookerd01"}
    assert reports["bookerd01"].status == "Questionable"


def test_empty_records_fall_back_to_overlay():
    fallback = {"deroznde01": OUT_REPORT}
    reports = weekly.build_reports([("deroznde01", "DeMar DeRozan", "SAC")], records=[], fallback=fallback)
    assert reports == fallback
    # the caller's overlay is never mutated
    assert reports is not fallback


def test_no_records_and_no_overlay_means_everyone_healthy():
    assert weekly.build_reports([("a", "A B", "LAL")], records=[]) == {}


def test_records_none_fetches_the_feed(monkeypatch):
    called = []

    def fake_fetch():
        called.append(True)
        return [{"team": "LA Lakers", "last_name": "James", "status": "Out",
                 "injury_type": "leg", "date": "2026-12-26",
                 "long_comment": "expected back January 2", "short_comment": ""}]

    monkeypatch.setattr("hoops_warlock.injury_report.fetch_espn_injury_records", fake_fetch)
    reports = weekly.build_reports([("jamesle01", "LeBron James", "LAL")])
    assert called == [True]
    assert reports["jamesle01"].expected_return_date == date(2027, 1, 2)


# --------------------------------------------------------------------------
# playing_status / available_playing
# --------------------------------------------------------------------------

def test_no_game_that_day_is_dnp_not_out():
    assert weekly.playing_status("b", "Fri", SCHEDULE, DAY_DATES, {}) == weekly.DNP


def test_period_aware_out():
    out_until_jan2 = InjuryReport(status="Out", expected_return_date=date(2027, 1, 2))
    reports = {"a": out_until_jan2}
    # every game in the window is before the return date -> OUT
    assert [weekly.playing_status("a", d, SCHEDULE, DAY_DATES, reports) for d in ("Fri", "Sun")] == [
        weekly.OUT, weekly.OUT]
    # a player already back on the game day plays again
    returned = InjuryReport(status="Out", expected_return_date=date(2026, 12, 25))
    assert weekly.playing_status("a", "Fri", SCHEDULE, DAY_DATES, {"a": returned}) == weekly.PLAYING


def test_limited_counts_as_playing_but_is_surfaced():
    reports = {"c": InjuryReport(status="Day-To-Day")}
    assert weekly.playing_status("c", "Sat", SCHEDULE, DAY_DATES, reports) == weekly.LIMITED
    assert "c" in weekly.available_playing(["c"], "Sat", SCHEDULE, DAY_DATES, reports)


def test_healthy_player_is_playing_when_scheduled():
    assert weekly.playing_status("c", "Sat", SCHEDULE, DAY_DATES, {}) == weekly.PLAYING


def test_available_playing_filters_dnp_and_out():
    reports = {"a": OUT_REPORT}
    got = weekly.available_playing(list(SCHEDULE), "Fri", SCHEDULE, DAY_DATES, reports)
    assert got == ["c"]  # a is OUT, b has no Friday game
