"""
Leakage guard for the engineered feature set.

Proves that every feature in get_feature_columns() looks STRICTLY BACKWARD
from its target row: the target row's own game stats must never influence its
features. Three checks on synthetic data only (no app.db, no Kaggle, no
parquet — CI-safe):

  1. Future-blindness (truncation equivalence): engineering features on a
     frame truncated to gameDate < D must produce identical feature values
     for all rows with gameDate < D as engineering on the full frame.
  2. Same-row blindness (perturbation): scrambling ONLY a middle row's raw
     stat values must leave that row's features unchanged, while at least
     one later row's features DO change (non-vacuous).
  3. Hygiene: no raw current-game stat column may appear in
     get_feature_columns() output.
"""
import numpy as np
import pandas as pd
import pytest

from hoops_warlock import feature_engineering as fe
from hoops_warlock.feature_engineering import engineer_features, get_feature_columns

# Raw current-game stat columns that must NEVER be used as features
RAW_STAT_COLS = [
    'numMinutes', 'points', 'reboundsTotal', 'assists', 'steals', 'blocks',
    'turnovers', 'fieldGoalsMade', 'fieldGoalsAttempted',
    'threePointersMade', 'threePointersAttempted',
    'freeThrowsMade', 'freeThrowsAttempted',
    'reboundsOffensive', 'reboundsDefensive', 'foulsPersonal',
    'plusMinusPoints', 'fieldGoalsPercentage', 'threePointersPercentage',
    'freeThrowsPercentage',
    # Mapped uppercase columns (TARGETS + MP/PF)
    'MP', 'STL', 'BLK', 'TOV', 'FGM', 'FGA', '3PM', '3PA',
    'FTM', 'FTA', 'OREB', 'DREB', 'AST', 'PF',
]

# Cutoff for the truncation test: mid second season
CUTOFF = pd.Timestamp('2024-01-15')


@pytest.fixture(autouse=True)
def _no_db(monkeypatch):
    """engineer_features queries app.db for positions/team coords/height-weight;
    stub them out so the test is CI-safe (no app.db required). None affect
    leakage: they only feed position fallback, legacy coords, and top-n context."""
    monkeypatch.setattr(fe, '_get_player_positions', lambda db_path='app.db': {})
    monkeypatch.setattr(fe, '_get_team_coords', lambda db_path='app.db': {})
    monkeypatch.setattr(fe, '_get_player_height_weights', lambda db_path='app.db': {})


def _make_synthetic_frame() -> pd.DataFrame:
    """Multiple players on opposing teams; 40 unique game dates each spanning two
    NBA seasons (Oct 2022-Jun 2023 and Oct 2023-Jun 2024), with a few DNP
    (0-minute) games sprinkled in. 10 players per team so top-n context
    produces non-zero values (need >= top_n+1 players after excluding target)."""
    rows = []
    # 10 players on Test Home (pid 101-110), 10 on Test Away (pid 201-210)
    players = ([(pid, 'Test Home', 'Test Away') for pid in range(101, 111)] +
               [(pid, 'Test Away', 'Test Home') for pid in range(201, 211)])
    positions = ['PG', 'SG', 'SF', 'PF', 'C']
    for pid, team, opp in players:
        dates = (list(pd.date_range('2022-10-15', periods=20, freq='9D')) +
                 list(pd.date_range('2023-10-15', periods=20, freq='9D')))
        rng = np.random.default_rng(pid)
        for i, d in enumerate(dates):
            played = (i % 7 != 0)  # every 7th game is a DNP
            base = 25.0 if played else 0.0
            rows.append({
                'gameDate': d,
                'personId': pid,
                'numMinutes': base,
                'steals': float(rng.integers(0, 4)),
                'blocks': float(rng.integers(0, 3)),
                'turnovers': float(rng.integers(0, 5)),
                'fieldGoalsMade': float(rng.integers(0, 11)),
                'fieldGoalsAttempted': float(rng.integers(0, 20)),
                'threePointersMade': float(rng.integers(0, 6)),
                'threePointersAttempted': float(rng.integers(0, 10)),
                'freeThrowsMade': float(rng.integers(0, 10)),
                'freeThrowsAttempted': float(rng.integers(0, 12)),
                'reboundsOffensive': float(rng.integers(0, 5)),
                'reboundsDefensive': float(rng.integers(0, 9)),
                'assists': float(rng.integers(0, 10)),
                'foulsPersonal': float(rng.integers(0, 5)),
                'plusMinusPoints': float(rng.integers(-15, 16)),
                'points': float(rng.integers(0, 30)),
                'reboundsTotal': float(rng.integers(0, 12)),
                'fieldGoalsPercentage': float(rng.uniform(0.2, 0.7)),
                'freeThrowsPercentage': float(rng.uniform(0.4, 1.0)),
                'threePointersPercentage': float(rng.uniform(0.0, 0.6)),
                'playerteamName': team,
                'opponentteamName': opp,
                'home': float(i % 2),
                'win': float(rng.integers(0, 2)),
                'startingPosition': positions[pid % 5],
                'gameId': f'{pid}-{i}',
                'comment': f'{team} at {opp} game {i}',
            })
    return pd.DataFrame(rows)


def _engineer(player_df: pd.DataFrame, full_dataset: pd.DataFrame,
              enable_topn: bool = False) -> pd.DataFrame:
    return engineer_features(player_df.copy(), full_dataset=full_dataset,
                             enable_topn=enable_topn)


def test_truncation_equivalence_future_blindness():
    """Features for rows before the cutoff must be identical whether computed
    on the full frame or on a frame truncated to gameDate < CUTOFF.
    Runs with enable_topn=True to verify top-n context is also backward-looking."""
    full = _make_synthetic_frame()
    truncated = full[full['gameDate'] < CUTOFF].copy()

    player_full = full[full['personId'] == 101].copy()
    player_trunc = truncated[truncated['personId'] == 101].copy()

    eng_full = _engineer(player_full, full, enable_topn=True)
    eng_trunc = _engineer(player_trunc, truncated, enable_topn=True)

    # Non-vacuous: assert top-n columns are non-zero (enough players in frame)
    # Top-n columns are prefixed teammate_ / opponent_ (unique to this block)
    topn_cols = [c for c in eng_full.columns if c.startswith(('teammate_', 'opponent_'))]
    assert topn_cols, "no top-n columns found"
    nonzero_topn = eng_full[topn_cols].apply(pd.to_numeric, errors='coerce').fillna(0)
    assert (nonzero_topn != 0).any().any(), (
        "top-n columns are all zero — synthetic frame lacks enough players"
    )

    # Same rows, same order (truncation only drops later rows)
    assert len(eng_trunc) == len(eng_full[eng_full['gameDate'] < CUTOFF])
    assert (eng_trunc['gameDate'].values ==
            eng_full[eng_full['gameDate'] < CUTOFF]['gameDate'].values).all()

    feat_cols = get_feature_columns(eng_full)
    assert feat_cols, "no feature columns found"

    a = eng_full[eng_full['gameDate'] < CUTOFF][feat_cols].reset_index(drop=True)
    b = eng_trunc[feat_cols].reset_index(drop=True)
    mismatches = []
    for col in feat_cols:
        if not np.allclose(a[col].to_numpy(dtype=float),
                           b[col].to_numpy(dtype=float),
                           equal_nan=True):
            mismatches.append(col)
    assert not mismatches, (
        f"features for rows before {CUTOFF.date()} changed when future games "
        f"were removed (leakage): {mismatches}"
    )


def test_same_row_perturbation_blindness():
    """Scrambling ONLY a middle row's raw stats must not change that row's
    features; at least one later row's features must change (non-vacuous).
    Runs with enable_topn=True to verify top-n context is also backward-looking."""
    full = _make_synthetic_frame()
    player = full[full['personId'] == 101].copy().reset_index(drop=True)

    mid = len(player) // 2  # middle row
    scrambled = full.copy()
    # Locate the same row in the full frame (player 101, mid-th game)
    pid_mask = (scrambled['personId'] == 101)
    target_idx = scrambled.index[pid_mask][mid]
    stat_cols = [c for c in RAW_STAT_COLS if c in scrambled.columns]
    for col in stat_cols:
        scrambled.loc[target_idx, col] = 999.0  # clearly different values

    eng_full = _engineer(player, full, enable_topn=True)
    eng_scr = _engineer(player, scrambled, enable_topn=True)

    feat_cols = get_feature_columns(eng_full)
    assert feat_cols

    # The perturbed row's own features must be UNCHANGED
    row_full = eng_full.iloc[[mid]][feat_cols].to_numpy(dtype=float).ravel()
    row_scr = eng_scr.iloc[[mid]][feat_cols].to_numpy(dtype=float).ravel()
    changed_own = [c for c, x, y in zip(feat_cols, row_full, row_scr)
                   if not np.isclose(x, y, equal_nan=True)]
    assert not changed_own, (
        f"perturbing row {mid}'s raw stats changed its own features (leakage): "
        f"{changed_own}"
    )

    # Non-vacuous: at least one LATER row's features must have changed
    later = slice(mid + 1, None)
    later_full = eng_full.iloc[later][feat_cols].to_numpy(dtype=float)
    later_scr = eng_scr.iloc[later][feat_cols].to_numpy(dtype=float)
    changed_later = [c for c, x, y in zip(feat_cols, later_full.T, later_scr.T)
                     if not np.allclose(x, y, equal_nan=True)]
    assert changed_later, (
        "no later row's features changed after perturbation — test is vacuous"
    )


def test_no_raw_stat_columns_in_features():
    """No raw current-game stat column may appear as a feature."""
    full = _make_synthetic_frame()
    player = full[full['personId'] == 101].copy()
    eng = _engineer(player, full)
    feat_cols = set(get_feature_columns(eng))
    leaked = [c for c in RAW_STAT_COLS if c in feat_cols]
    assert not leaked, f"raw current-game stat columns leaked into features: {leaked}"


def test_designed_columns_present_as_features():
    """All designed feature groups must be present and numeric."""
    full = _make_synthetic_frame()
    player = full[full['personId'] == 101].copy()
    eng = _engineer(player, full)
    feat_cols = get_feature_columns(eng)

    shorts = ['mp', 'stl', 'blk', 'tov', 'fgm', 'fga', '3pm', '3pa', 'ftm',
              'fta', 'oreb', 'dreb', 'ast', 'pf', 'pm']
    raw_last_10 = [f'{s}_last_{i}' for s in shorts for i in range(1, 11)]
    last_season = [f'{s}_last_season' for s in shorts[:14]]
    variance = ([f'{s}_trend_ratio' for s in shorts[:14]] +
                ['b2b_count_last_10'])
    h2h = [f'{p}_{st}_{i}' for p in ('h2h', 'opp_h2h')
           for st in ('pts', 'reb', 'ast', 'stl', 'blk', 'tov', 'pm', 'is_home')
           for i in range(1, 6)]

    for group, cols in [('raw_last_10', raw_last_10), ('last_season', last_season),
                        ('variance', variance), ('h2h', h2h)]:
        missing = [c for c in cols if c not in feat_cols]
        assert not missing, f"{group} columns missing from features: {missing[:5]}..."
        for c in cols:
            assert pd.api.types.is_float_dtype(eng[c]), f"{c} is not float"
            assert not eng[c].isna().any(), f"{c} contains NaN"

    # P3 base finalization pruned the variance family: the per-stat
    # *_std_last_10, dnp_count_last_10 and mp_trend columns are derivable from
    # the raw last-10 columns and must NOT reappear as features.
    removed = ([f'{s}_std_last_10' for s in shorts[:14]] +
               ['dnp_count_last_10', 'mp_trend'])
    leaked_removed = [c for c in removed if c in feat_cols]
    assert not leaked_removed, f"pruned variance columns reappeared: {leaked_removed}"

    # Counts: 150 + 14 + 15 + 80 = 259 designed columns
    assert len(raw_last_10) == 150
    assert len(last_season) == 14
    assert len(variance) == 15
    assert len(h2h) == 80