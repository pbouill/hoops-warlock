"""
P1 feature-registry contract tests (fast, CI-safe — no Kaggle, no app.db).

Guards for the typed feature base (docs/feature_architecture.md, P1):

  1. Equivalence (the behavior-preserving contract): ``BaseFeatureSet.for_rf()``
     must be identical — same columns, same order — to the legacy exclusion-list
     implementation that ``get_feature_columns`` used before P1
     (``_legacy_feature_columns``). Proven on a synthetic engineered frame and a
     hand-built frame covering every FeatureType + the real exclusion-list columns.
  2. Typing validation: representative features land in their expected
     FeatureType, and no column ``get_feature_columns`` keeps is typed
     HIGH_CARD/CONSTANT/RAW (no silent leak into the RF view).
  3. Vocab ownership: ``_build_vocabs`` produces sorted-unique value->id maps
     with id 0 reserved for unknown/missing.
"""
import glob
import os

import numpy as np
import pandas as pd
import pytest

from hoops_warlock import feature_engineering as fe
from hoops_warlock.feature_engineering import (
    _legacy_feature_columns,
    engineer_features,
    get_feature_columns,
)
from hoops_warlock.feature_registry import BaseFeatureSet, FeatureType

# Reuse the synthetic engineered-frame builder from the leakage suite (CI-safe).
from test_feature_leakage import _make_synthetic_frame

# One small per-player parquet for a real-data equivalence check (skipped when
# the data directory is absent, e.g. in a minimal CI checkout).
_HERE = os.path.dirname(os.path.abspath(__file__))
_PARQUET = sorted(glob.glob(os.path.join(_HERE, 'data', 'players_parquet', '*.parquet')))


@pytest.fixture(autouse=True)
def _no_db(monkeypatch):
    """engineer_features queries app.db for positions/team coords/height-weight;
    stub them out so these tests are CI-safe (no app.db required). None affect
    the feature-selection logic under test."""
    monkeypatch.setattr(fe, '_get_player_positions', lambda db_path='app.db': {})
    monkeypatch.setattr(fe, '_get_team_coords', lambda db_path='app.db': {})
    monkeypatch.setattr(fe, '_get_player_height_weights', lambda db_path='app.db': {})


def _engineered_frame(enable_topn: bool = False) -> pd.DataFrame:
    full = _make_synthetic_frame()
    player = full[full['personId'] == 101].copy()
    return engineer_features(player, full_dataset=full, enable_topn=enable_topn)


# ---------------------------------------------------------------------------
# 1. Equivalence — the behavior-preserving guard
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('enable_topn', [False, True])
def test_for_rf_equivalent_to_legacy_on_engineered_frame(enable_topn):
    """for_rf() must match the legacy exclusion-list implementation exactly
    (same columns, same order) on a real engineered frame, and get_feature_columns
    must delegate identically."""
    eng = _engineered_frame(enable_topn=enable_topn)
    legacy = _legacy_feature_columns(eng)
    assert legacy, "legacy produced no feature columns — test would be vacuous"

    base = BaseFeatureSet(eng)
    # The behavior-preserving proof: typed projection == legacy exclusion list.
    assert base.for_rf() == legacy
    # The public entry point delegates to the projection identically.
    assert get_feature_columns(eng) == legacy
    assert get_feature_columns(eng) == base.for_rf()


def test_for_rf_equivalent_on_handbuilt_frame_covers_every_type():
    """A frame exercising every FeatureType + the real exclusion-list columns:
    for_rf() keeps exactly the CONTINUOUS/BINARY/LOW_CARD_CAT numeric columns,
    in order, matching the legacy filter."""
    df = pd.DataFrame({
        # RAW_IDENTIFIER — metadata / identifiers
        'gameId': ['g1', 'g2', 'g3'],
        'personId': [1, 2, 3],
        'date': pd.to_datetime(['2024-01-01', '2024-01-02', '2024-01-03']),
        'comment': ['a', 'b', 'c'],
        # raw current-game stats + targets (excluded by name)
        'points': [10.0, 20.0, 30.0],
        'numMinutes': [30.0, 31.0, 32.0],
        'MP': [30.0, 31.0, 32.0],
        'STL': [1.0, 2.0, 0.0],
        'win': [1.0, 0.0, 1.0],
        'home': [1.0, 0.0, 1.0],
        # tokenized categorical codes (int8 metadata)
        'opponent_team': np.int8([0, 1, 2]),
        'position': np.int8([0, 1, 2]),
        # low-card categorical that varies per game (int32 -> legacy dtype filter drops it)
        'day_of_week': np.int32([0, 1, 2]),
        # kept features
        'mp_last_1': [1.0, 2.0, 3.0],        # CONTINUOUS
        'team_win_pct': [0.5, 0.6, 0.4],      # CONTINUOUS
        'is_home': [1.0, 0.0, 1.0],           # BINARY
        'back_to_back': np.int64([0, 1, 0]),  # BINARY
        'days_rest': [1.0, 2.0, 3.0],         # CONTINUOUS
        'game_num': np.int64([1, 2, 3]),      # CONTINUOUS
        'player_age': [25.0, 25.0, 25.0],     # CONTINUOUS (override; see typing test)
        'h2h_is_home_1': [1.0, 0.0, 1.0],     # BINARY
    })

    legacy = _legacy_feature_columns(df)
    base = BaseFeatureSet(df)
    assert base.for_rf() == legacy
    assert get_feature_columns(df) == legacy
    # The kept set is exactly the numeric, non-excluded columns, in df order.
    assert legacy == ['mp_last_1', 'team_win_pct', 'is_home', 'back_to_back',
                      'days_rest', 'game_num', 'player_age', 'h2h_is_home_1']


@pytest.mark.skipif(not _PARQUET, reason="no data/players_parquet available")
def test_for_rf_equivalent_on_real_parquet_frame():
    """Same equivalence guard on a real per-player engineered frame."""
    df = pd.read_parquet(_PARQUET[0])
    eng = engineer_features(df.copy(), full_dataset=df, enable_topn=False)
    legacy = _legacy_feature_columns(eng)
    assert legacy, "legacy produced no feature columns — test would be vacuous"
    base = BaseFeatureSet(eng)
    assert base.for_rf() == legacy
    assert get_feature_columns(eng) == legacy


# ---------------------------------------------------------------------------
# 2. Typing validation
# ---------------------------------------------------------------------------

def test_typing_representative_features():
    """Representative features land in their expected FeatureType."""
    types = BaseFeatureSet(_engineered_frame()).types
    expected = {
        'is_home': FeatureType.BINARY,
        'back_to_back': FeatureType.BINARY,
        'day_of_week': FeatureType.LOW_CARD_CAT,
        'points': FeatureType.CONTINUOUS,
        'personId': FeatureType.RAW_IDENTIFIER,
        'gameId': FeatureType.RAW_IDENTIFIER,
        'opponent_team': FeatureType.HIGH_CARD_ID,
    }
    for col, ftype in expected.items():
        assert types[col] == ftype, f"{col}: expected {ftype}, got {types[col]}"

    # Documented choice: the target player's position is CONSTANT_PER_PLAYER
    # (zero variance within a per-player model). Age/experience
    # (player_age/nba_experience) are semantically CONSTANT_PER_PLAYER
    # demographics, but the legacy RF path emits them as (constant) features, so
    # they are OVERRIDDEN to CONTINUOUS to preserve RF equivalence. Revisit in
    # P4 when the demographics bulk-load fix lands.
    assert types['position'] == FeatureType.CONSTANT_PER_PLAYER
    assert types['player_age'] == FeatureType.CONTINUOUS
    assert types['nba_experience'] == FeatureType.CONTINUOUS


def test_no_high_card_or_raw_leaks_into_rf():
    """Every column get_feature_columns keeps must be typed CONTINUOUS/BINARY/
    LOW_CARD_CAT — no silent leak of HIGH_CARD/CONSTANT/RAW into the RF view."""
    eng = _engineered_frame()
    base = BaseFeatureSet(eng)
    kept = get_feature_columns(eng)
    assert kept, "no feature columns — test would be vacuous"
    rf_types = {FeatureType.CONTINUOUS, FeatureType.BINARY, FeatureType.LOW_CARD_CAT}
    bad = {c: base.types[c] for c in kept if base.types[c] not in rf_types}
    assert not bad, f"non-RF-safe types leaked into features: {bad}"


# ---------------------------------------------------------------------------
# 3. Vocab ownership
# ---------------------------------------------------------------------------

def test_build_vocabs_sorted_unique_zero_reserved():
    """_build_vocabs yields sorted-unique value->id maps with id 0 reserved for
    unknown/missing (ids are 1-based over observed values)."""
    vocabs = BaseFeatureSet(_engineered_frame()).vocabs
    for col in ('day_of_week', 'opponent_team'):
        assert col in vocabs, f"{col} (LOW_CARD_CAT/HIGH_CARD_ID) should have a vocab"
        vocab = vocabs[col]
        keys = list(vocab.keys())
        # sorted + unique observed values
        assert all(keys[i] <= keys[i + 1] for i in range(len(keys) - 1)), \
            f"{col} vocab keys not sorted: {keys}"
        assert len(set(keys)) == len(keys), f"{col} vocab keys not unique: {keys}"
        # ids are 1-based; 0 reserved for unknown/missing
        ids = list(vocab.values())
        assert 0 not in ids, f"{col} vocab uses id 0 (reserved for unknown): {ids}"
        assert set(ids) == set(range(1, len(ids) + 1)), \
            f"{col} vocab ids not 1..N: {ids}"