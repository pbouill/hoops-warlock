"""Tests for the league-config loader.

CI-safe: these exercise the committed ``league.example.yaml`` plus temporary
configs written to ``tmp_path`` — they never depend on the gitignored
``league.local.yaml`` (which won't exist in CI).
"""

from __future__ import annotations

import dataclasses
import textwrap
from pathlib import Path

import pytest

from hoops_warlock import league_config as lc
from hoops_warlock import league_scoring, roster


def test_example_loads_with_empty_roster():
    cfg = lc.load(lc._EXAMPLE)
    assert cfg.players == ()
    # declared format must mirror the engine (drift guard already passed in load)
    assert cfg.scoring.categories == tuple(league_scoring.CATEGORIES)
    assert cfg.scoring.inverted == frozenset(league_scoring.LOWER_IS_BETTER)
    assert cfg.moves_per_week == 4


def test_player_parsing_and_groups(tmp_path: Path):
    p = tmp_path / "league.yaml"
    p.write_text(
        textwrap.dedent(
            """
            league:
              moves_per_week: 3
            roster:
              starter_slots: [PG, SG, G, SF, PF, F, C, UTIL, UTIL, UTIL]
              bench_slots: 4
              il_slots: 2
              players:
                - {slug: joki0c01, name: "N. Jokic", positions: [C], team: DEN, group: starter}
                - {slug: duranja01, name: "K. Durant", positions: [SF, PF], team: PHX, group: il}
            """
        )
    )
    cfg = lc.load(p)
    assert len(cfg.players) == 2
    jok = next(x for x in cfg.players if x.slug == "joki0c01")
    assert jok.positions == frozenset({"C"})
    assert jok.group == "starter"
    assert cfg.moves_per_week == 3
    # IL players are excluded from active (startable) pool
    assert len(cfg.active_players) == 1
    assert len(cfg.il) == 1
    assert cfg.starters[0].slug == "joki0c01"


def test_resolution_explicit_path_wins(tmp_path: Path):
    p = tmp_path / "custom.yaml"
    p.write_text(
        "league:\n  moves_per_week: 7\n"
        "roster:\n  starter_slots: [PG, SG, G, SF, PF, F, C, UTIL, UTIL, UTIL]\n"
        "  bench_slots: 4\n  il_slots: 2\n  players: []\n"
    )
    cfg = lc.load(p)
    assert cfg.source == p
    assert cfg.moves_per_week == 7


def test_resolution_env_var(tmp_path: Path, monkeypatch):
    p = tmp_path / "env.yaml"
    p.write_text(
        "league:\n  moves_per_week: 5\n"
        "roster:\n  starter_slots: [PG, SG, G, SF, PF, F, C, UTIL, UTIL, UTIL]\n"
        "  bench_slots: 4\n  il_slots: 2\n  players: []\n"
    )
    monkeypatch.setenv("LEAGUE_CONFIG", str(p))
    cfg = lc.load()
    assert cfg.source == p
    assert cfg.moves_per_week == 5


def test_missing_config_raises(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LEAGUE_CONFIG", str(tmp_path / "nope.yaml"))
    with pytest.raises(FileNotFoundError):
        lc.load()


def test_drift_guard_rejects_bad_categories():
    cfg = lc.load(lc._EXAMPLE)
    bad = dataclasses.replace(cfg, scoring=dataclasses.replace(cfg.scoring, categories=("pts",)))
    with pytest.raises(ValueError, match="categories"):
        lc._validate_against_engine(bad)


def test_drift_guard_rejects_bad_inverted():
    cfg = lc.load(lc._EXAMPLE)
    bad = dataclasses.replace(
        cfg, scoring=dataclasses.replace(cfg.scoring, inverted=frozenset())
    )
    with pytest.raises(ValueError, match="inverted"):
        lc._validate_against_engine(bad)


def test_drift_guard_rejects_bad_slots():
    cfg = lc.load(lc._EXAMPLE)
    bad = dataclasses.replace(cfg, structure=dataclasses.replace(cfg.structure, starter_slots=("PG",)))
    with pytest.raises(ValueError, match="starter_slots"):
        lc._validate_against_engine(bad)


def test_drift_guard_accepts_engine_consistent():
    # the example is engine-consistent by construction; guard must not raise
    cfg = lc.load(lc._EXAMPLE)
    lc._validate_against_engine(cfg)
    assert len(cfg.structure.starter_slots) == roster.N_STARTERS
    assert cfg.structure.bench_slots == roster.N_BENCH
    assert cfg.structure.il_slots == len(roster.IL_SLOTS)


def test_example_has_empty_league_state():
    # league-state (my_team/teams/schedule) is optional; the committed example
    # carries none, so it must load with empty defaults (backward compatible).
    cfg = lc.load(lc._EXAMPLE)
    assert cfg.my_team == ""
    assert cfg.teams == ()
    assert cfg.schedule == ()
    assert cfg.opponent_for_week(9) is None


def test_league_state_parsing_and_lookup(tmp_path: Path):
    p = tmp_path / "league.yaml"
    p.write_text(
        textwrap.dedent(
            """
            league:
              moves_per_week: 4
            roster:
              starter_slots: [PG, SG, G, SF, PF, F, C, UTIL, UTIL, UTIL]
              bench_slots: 4
              il_slots: 2
              players: []
            my_team: "Team A"
            teams:
              - {name: "Team A", rank: 1, record: [5, 2, 1]}
              - {name: "Team B", rank: 2, record: [3, 4, 1]}
            schedule:
              - week: 9
                matchups:
                  - ["Team A", "Team B"]
                  - ["Team C", "Team D"]
            """
        )
    )
    cfg = lc.load(p)
    assert cfg.my_team == "Team A"
    assert len(cfg.teams) == 2
    a = cfg.team("Team A")
    assert a is not None and a.rank == 1 and a.record == (5, 2, 1)
    assert cfg.team("Missing") is None
    assert len(cfg.schedule) == 2
    assert cfg.schedule[0].week == 9 and cfg.schedule[0].team_a == "Team A"
    # opponent lookup resolves my_team's fixture; unknown week -> None
    assert cfg.opponent_for_week(9) == "Team B"
    assert cfg.opponent_for_week(10) is None