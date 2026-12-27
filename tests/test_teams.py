"""Tests for the canonical team registry and the players.nba_team_name bridge.

CI-safe: the db-facing tests build a minimal ``nba_teams``/``players`` schema in
``tmp_path`` — they never touch the real ``app.db``.
"""

from __future__ import annotations

import sqlite3

import pytest

from hoops_warlock import teams


@pytest.fixture
def con(tmp_path):
    """Minimal db mirroring the columns the bridge reads/writes."""
    path = tmp_path / "test.db"
    c = sqlite3.connect(path)
    c.executescript(
        """
        CREATE TABLE nba_teams (id INTEGER PRIMARY KEY, team_code TEXT);
        CREATE TABLE players (
            player_slug TEXT PRIMARY KEY,
            nba_team_id INTEGER REFERENCES nba_teams(id),
            updated_at DATETIME
        );
        """
    )
    c.executemany(
        "INSERT INTO nba_teams (id, team_code) VALUES (?, ?)",
        [(1, "BOS"), (2, "LAL"), (3, "POR")],
    )
    c.executemany(
        "INSERT INTO players (player_slug, nba_team_id) VALUES (?, ?)",
        [("tatumj01", 1), ("jamesl01", 2), ("unknownguy01", None)],
    )
    c.commit()
    yield c
    c.close()


# --------------------------------------------------------------------- registry


def test_registry_is_complete_and_consistent():
    assert len(teams.TEAMS) == 30
    assert len({t.abbrev for t in teams.TEAMS}) == 30
    assert len({t.nickname for t in teams.TEAMS}) == 30
    assert all(len(t.abbrev) == 3 and t.abbrev.isupper() for t in teams.TEAMS)
    assert teams.abbreviations() == tuple(t.abbrev for t in teams.TEAMS)


def test_display_name():
    lal = teams.by_abbrev("LAL")
    assert lal is not None
    assert lal.display_name == "Los Angeles Lakers"
    assert teams.display_name("lal") == "Los Angeles Lakers"
    assert teams.display_name("Lakers") == "Los Angeles Lakers"
    assert teams.display_name("NOPE") is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("LAL", "LAL"),
        ("lal", "LAL"),
        ("  lal ", "LAL"),
        ("Lakers", "LAL"),
        ("los angeles lakers", "LAL"),
        ("Los Angeles Lakers", "LAL"),
        ("Trail Blazers", "POR"),
        ("Blazers", "POR"),
        ("Portland Trail Blazers", "POR"),
        ("76ers", "PHI"),
        ("Philadelphia 76ers", "PHI"),
        ("", None),
        (None, None),
        ("Real Madrid", None),
    ],
)
def test_normalize(value, expected):
    assert teams.normalize(value) == expected


def test_espn_display_names_round_trip():
    """Every franchise's ESPN-style name resolves back to its own code."""
    for team in teams.TEAMS:
        assert teams.espn_team_to_abbrev(team.display_name) == team.abbrev


def test_espn_suffix_matching_prefers_longest_nickname():
    # "Blazers" is a suffix of "Trail Blazers"; both must land on POR, and a
    # longer nickname must never be shadowed by a shorter one.
    assert teams.espn_team_to_abbrev("Portland Trail Blazers") == "POR"
    assert teams.espn_team_to_abbrev("New York Knicks") == "NYK"


@pytest.mark.parametrize(
    ("opponent", "expected"),
    [
        ("DEN vs. UTA", "DEN"),
        ("ORL vs. PHX", "ORL"),
        ("DEN @ CHA", "DEN"),
        ("LAL @ BOS", "LAL"),
        ("  GSW vs. SAC", "GSW"),
        ("XXX vs. SAC", None),  # not a franchise
        ("", None),
        (None, None),
    ],
)
def test_team_from_opponent_takes_the_leading_side(opponent, expected):
    assert teams.team_from_opponent(opponent) == expected


def test_frozen_tokenizer_vocab_is_unchanged():
    """Trained tokenizers index teams positionally — the vocab must not shift.

    ``CHO`` is a legacy Charlotte code kept deliberately; dropping it would
    renumber every later team and invalidate existing checkpoints.
    """
    assert "CHO" in teams.FROZEN_TEAM_VOCAB
    assert len(teams.FROZEN_TEAM_VOCAB) == 31
    assert set(teams.abbreviations()) <= set(teams.FROZEN_TEAM_VOCAB)


# ------------------------------------------------------------------ availability


def test_availability_reexports_the_registry():
    """The ESPN feed helper must not carry its own drifting copy."""
    from hoops_warlock import availability

    assert availability.NICKNAME2ABBREV is teams.NICKNAME2ABBREV
    assert availability.espn_team_to_abbrev("Phoenix Suns") == "PHX"


# ------------------------------------------------------------------- tokenization


def test_tokenizer_uses_the_frozen_vocab():
    tokenization = pytest.importorskip(
        "hoops_warlock.tokenization",
        reason="tokenization.py removed from the repo; vocab contract kept in teams",
    )

    tok = tokenization.FeatureTokenizer()
    vocab = tok.team_tokenizer.token_to_id
    # ids are positional: the exact order (special tokens first, legacy 'CHO'
    # included) is what trained checkpoints index against.
    assert sorted(vocab, key=vocab.__getitem__) == [
        "<PAD>", "<UNK>", *teams.FROZEN_TEAM_VOCAB
    ]


# ------------------------------------------------------------------------- db


def test_ensure_column_is_idempotent(con):
    assert teams.ensure_team_name_column(con) is True
    assert teams.ensure_team_name_column(con) is False


def test_backfill_from_team_id(con):
    counts = teams.backfill_player_team_names(con)
    assert counts["from_team_id"] == 2
    assert counts["unresolved"] == 1  # unknownguy01 has no nba_team_id

    rows = dict(con.execute("SELECT player_slug, nba_team_name FROM players").fetchall())
    assert rows == {"tatumj01": "BOS", "jamesl01": "LAL", "unknownguy01": None}


def test_backfill_is_idempotent(con):
    teams.backfill_player_team_names(con)
    assert teams.backfill_player_team_names(con)["unchanged"] == 2


def test_backfill_slug_map_fills_gaps(con):
    counts = teams.backfill_player_team_names(
        con, slug_teams={"unknownguy01": "Portland Trail Blazers"}
    )
    assert counts["from_slug_map"] == 1
    assert counts["from_team_id"] == 2
    row = con.execute(
        "SELECT nba_team_name FROM players WHERE player_slug = 'unknownguy01'"
    ).fetchone()
    assert row == ("POR",)


def test_backfill_prefers_team_id_over_slug_map(con):
    teams.backfill_player_team_names(con, slug_teams={"jamesl01": "BOS"})
    row = con.execute(
        "SELECT nba_team_name FROM players WHERE player_slug = 'jamesl01'"
    ).fetchone()
    assert row == ("LAL",)


def test_player_team_reads_column_then_falls_back(con):
    # no column yet -> falls back to the nba_team_id join
    assert teams.player_team(con, "tatumj01") == "BOS"
    assert teams.player_team(con, "nobody01") is None

    teams.backfill_player_team_names(con)
    assert teams.player_team(con, "jamesl01") == "LAL"


def test_player_team_refresh_writes_back(con):
    teams.ensure_team_name_column(con)
    assert teams.player_team(con, "tatumj01", refresh=True) == "BOS"
    row = con.execute(
        "SELECT nba_team_name FROM players WHERE player_slug = 'tatumj01'"
    ).fetchone()
    assert row == ("BOS",)


def test_player_team_normalizes_a_stale_column_value(con):
    teams.ensure_team_name_column(con)
    con.execute("UPDATE players SET nba_team_name = 'Boston Celtics' WHERE player_slug = 'tatumj01'")
    con.commit()
    assert teams.player_team(con, "tatumj01") == "BOS"


# ------------------------------------------------------------------ slug map


def test_load_slug_team_map_normalizes_and_drops(tmp_path):
    src = tmp_path / "team_mapping.json"
    src.write_text('{"jamesl01": "Los Angeles Lakers", "tatumj01": "BOS", "ghostguy01": "Real Madrid"}')
    assert teams.load_slug_team_map(src) == {"jamesl01": "LAL", "tatumj01": "BOS"}


def test_load_slug_team_map_missing_file(tmp_path):
    assert teams.load_slug_team_map(tmp_path / "nope.json") == {}


def test_refresh_player_team_names_opens_the_db_itself(tmp_path):
    db = tmp_path / "repo.db"
    con = sqlite3.connect(db)
    con.executescript(
        """
        CREATE TABLE nba_teams (id INTEGER PRIMARY KEY, team_code TEXT);
        CREATE TABLE players (
            player_slug TEXT PRIMARY KEY, nba_team_id INTEGER, updated_at DATETIME
        );
        INSERT INTO nba_teams VALUES (1, 'BOS'), (2, 'LAL');
        INSERT INTO players (player_slug, nba_team_id) VALUES ('tatumj01', 1), ('ghostguy01', NULL);
        """
    )
    con.commit()
    con.close()

    snapshot = tmp_path / "team_mapping.json"
    snapshot.write_text('{"ghostguy01": "Utah Jazz"}')

    counts = teams.refresh_player_team_names(db, slug_map_path=snapshot)
    assert counts == {"from_team_id": 1, "from_slug_map": 1, "unchanged": 0, "unresolved": 0}

    con = sqlite3.connect(db)
    rows = dict(con.execute("SELECT player_slug, nba_team_name FROM players").fetchall())
    con.close()
    assert rows == {"tatumj01": "BOS", "ghostguy01": "UTA"}


def test_committed_snapshot_loads_and_covers_known_players():
    """The tracked snapshot is the interim backfill source; it must parse.

    Skipped when the snapshot has been removed from the repo — the loader's
    contract (``{}`` when absent) is covered by the tests above.
    """
    snapshot = teams.load_slug_team_map()
    if not (teams.REPO_ROOT / "team_mapping.json").exists():
        pytest.skip("team_mapping.json no longer tracked")
    assert snapshot, "team_mapping.json present but empty"
    assert all(code in teams.BY_ABBREV for code in snapshot.values())