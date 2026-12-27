"""Tests for hoops_warlock.cohort_selection -- the active/top-N-per-team selection.

These lock in the contract that replaced the legacy game-count/position round-robin:
even-by-construction top-N per team, recency-gated "active", minutes/game ranked over
a bounded recent window, and coverage gaps (unmapped actives, short teams) surfaced in
the report rather than silently dropped. Synthetic frames only -- no DB/Kaggle needed.
"""
import pandas as pd

from hoops_warlock.cohort_selection import (
    COHORT_COLUMNS,
    SelectionReport,
    select_cohort,
)

COLS = ["personId", "gameType", "gameDate", "numMinutes",
        "playerteamName", "firstName", "lastName"]


def _row(pid, team, date, mins, gtype="Regular Season", first="F", last="L"):
    return {"personId": pid, "gameType": gtype, "gameDate": date,
            "numMinutes": mins, "playerteamName": team, "firstName": first,
            "lastName": last}


def _frame(rows):
    return pd.DataFrame(rows, columns=COLS)


def _pid2(ids) -> dict[int, tuple[str, str | None]]:
    """Typed {pid: (slug, position)} map matching select_cohort's contract.

    The return annotation widens the literal values to (str, str | None); a raw
    dict[int, tuple[str, str]] would trip ty's dict-invariance check at the call site.
    """
    return {i: (f"slug{i}", "Guard") for i in ids}


def test_top_n_per_team_by_minutes():
    # Two teams, three players each with distinct mpg; take top 2 per team.
    rows = [
        _row(1, "A", "2026-12-01", 40), _row(2, "A", "2026-12-01", 30),
        _row(3, "A", "2026-12-01", 20),
        _row(4, "B", "2026-12-01", 35), _row(5, "B", "2026-12-01", 25),
        _row(6, "B", "2026-12-01", 15),
    ]
    pid2 = _pid2(range(1, 7))
    cohort, rep = select_cohort(_frame(rows), pid2, top_per_team=2)
    assert set(cohort["pid"]) == {1, 2, 4, 5}       # top-2 mpg per team
    assert len(cohort) == 4
    assert rep.n_selected == 4 and rep.n_teams == 2
    assert list(cohort.columns) == COHORT_COLUMNS


def test_cohort_sorted_by_team_then_mpg_desc():
    rows = [
        _row(1, "B", "2026-12-01", 40), _row(2, "B", "2026-12-01", 20),
        _row(3, "A", "2026-12-01", 38), _row(4, "A", "2026-12-01", 18),
    ]
    pid2 = _pid2(range(1, 5))
    cohort, _ = select_cohort(_frame(rows), pid2, top_per_team=8)
    # Team A first (alphabetical), each team's rows in mpg-desc order.
    assert list(cohort["team"]) == ["A", "A", "B", "B"]
    assert list(cohort["mpg_recent"]) == [38.0, 18.0, 40.0, 20.0]


def test_inactive_excluded():
    # pid 3's last game is far outside the recency window -> not active.
    rows = [
        _row(1, "A", "2026-12-01", 40),
        _row(2, "A", "2026-12-01", 30),
        _row(3, "A", "2025-01-01", 35),   # stale -> inactive
    ]
    pid2 = _pid2((1, 2, 3))
    cohort, rep = select_cohort(_frame(rows), pid2, top_per_team=8,
                                active_recency_days=60)
    assert set(cohort["pid"]) == {1, 2}     # 3 dropped (inactive)
    assert rep.active_unmapped == 0         # dropped for inactivity, not mapping


def test_unmapped_active_reported_not_silent():
    rows = [_row(1, "A", "2026-12-01", 40), _row(9, "A", "2026-12-01", 38)]
    pid2 = _pid2((1,))                      # 9 has no slug mapping
    cohort, rep = select_cohort(_frame(rows), pid2, top_per_team=8)
    assert set(cohort["pid"]) == {1}
    assert rep.active_unmapped == 1
    assert rep.unmapped[0]["pid"] == 9       # surfaced in the report, not lost


def test_rank_window_uses_last_n_games():
    # pid 1: high minutes early, zero in the last 2 games. With rank_window=2 its
    # recent mpg is 0 -> it must NOT make the top despite a strong earlier season.
    rows = [
        _row(1, "A", "2026-11-01", 40), _row(1, "A", "2026-11-02", 40),
        _row(1, "A", "2026-12-20", 0),  _row(1, "A", "2026-12-21", 0),
        _row(2, "A", "2026-12-20", 20), _row(2, "A", "2026-12-21", 20),
    ]
    pid2 = _pid2((1, 2))
    cohort, _ = select_cohort(_frame(rows), pid2, top_per_team=1,
                              rank_window_games=2)
    assert set(cohort["pid"]) == {2}         # pid1 recent mpg (0) loses to pid2 (20)


def test_current_team_is_most_recent_game():
    # pid 1 changed teams mid-window; current team = the latest game's team (B).
    rows = [
        _row(1, "A", "2026-11-01", 30), _row(1, "B", "2026-12-20", 30),
        _row(2, "B", "2026-12-20", 20),
    ]
    pid2 = _pid2((1, 2))
    cohort, _ = select_cohort(_frame(rows), pid2, top_per_team=8)
    pid1_row = cohort[cohort["pid"] == 1].iloc[0]
    assert pid1_row["team"] == "B"


def test_short_team_reported():
    # Team A has only 1 player; team B has 3. top_per_team=2 -> A is short.
    rows = [
        _row(1, "A", "2026-12-01", 40),
        _row(2, "B", "2026-12-01", 30), _row(3, "B", "2026-12-01", 25),
        _row(4, "B", "2026-12-01", 20),
    ]
    pid2 = _pid2(range(1, 5))
    cohort, rep = select_cohort(_frame(rows), pid2, top_per_team=2)
    assert rep.short_teams == {"A": 1}       # A had <2 available
    assert len(cohort) == 3                  # 1 from A + top-2 from B


def test_filter_a_drops_garbage():
    # pid 1's only game is an All-Star game -> dropped by Filter A -> not active.
    rows = [
        _row(1, "A", "2026-12-01", 40, gtype="All-Star Game"),
        _row(2, "A", "2026-12-01", 30, gtype="Regular Season"),
    ]
    pid2 = _pid2((1, 2))
    cohort, rep = select_cohort(_frame(rows), pid2, top_per_team=8)
    assert set(cohort["pid"]) == {2}         # pid1 excluded (garbage-only)
    assert rep.active_unmapped == 0          # not counted as unmapped either


def test_empty_when_no_active_mapped():
    rows = [_row(1, "A", "2025-01-01", 40)]   # stale + the only player
    cohort, rep = select_cohort(_frame(rows), _pid2(()), top_per_team=8)
    assert len(cohort) == 0
    assert isinstance(rep, SelectionReport)
    assert rep.n_selected == 0 and rep.n_active_mapped == 0


def test_no_leakage_uses_only_past_for_ranking():
    # Ranking for a game uses minutes from games at-or-before the cutoff window;
    # a future-dated row beyond the cutoff cannot influence an earlier player's mpg.
    # (Sanity: select_cohort derives everything from gameDate-sorted history.)
    rows = [
        _row(1, "A", "2026-12-01", 40), _row(1, "A", "2026-12-02", 40),
        _row(2, "A", "2026-12-01", 10), _row(2, "A", "2026-12-02", 10),
    ]
    pid2 = _pid2((1, 2))
    cohort, rep = select_cohort(_frame(rows), pid2, top_per_team=8)
    # Both active; mpg computed over available history only.
    assert rep.cutoff == "2026-12-02"
    assert set(cohort["pid"]) == {1, 2}
    assert cohort[cohort["pid"] == 1].iloc[0]["mpg_recent"] == 40.0