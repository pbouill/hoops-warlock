"""
Typed feature base + model projections (P1 of the feature architecture).

One canonical **base feature set**, every column **type-annotated**. Each model
path is a thin **projection** — a derived view of the base — never an independent
feature list. See ``docs/feature_architecture.md`` for the authoritative spec and
``docs/feature_audit.md`` for the current-state analysis.

This module implements P1 only:

- ``FeatureType`` — the type taxonomy.
- ``BaseFeatureSet`` — infers a type for every column (``_classify``), owns the
  categorical vocab maps (``_build_vocabs``), and exposes ``for_rf()`` (the
  tree-safe projection that replaces the manual exclusion list in
  ``get_feature_columns``). ``for_torch()`` / ``for_generalized()`` are P3/P4
  stubs.

The P1 contract is **behavior-preserving**: ``for_rf()`` must produce output
identical (same columns, same order) to the legacy ``get_feature_columns()``.
That equivalence is enforced by ``test_feature_registry.py``.
"""

from __future__ import annotations

from enum import Enum

import numpy as np
import pandas as pd


class FeatureType(Enum):
    """Semantic type of a base feature (see docs/feature_architecture.md)."""

    CONTINUOUS = "continuous"            # real-valued stat/average
    BINARY = "binary"                    # 0/1 flag
    LOW_CARD_CAT = "low_card_cat"        # categorical, small vocab, varies per game
    HIGH_CARD_ID = "high_card_id"        # categorical ID, larger vocab
    CONSTANT_PER_PLAYER = "constant_per_player"  # zero variance within a per-player model
    RAW_IDENTIFIER = "raw_identifier"    # never a feature (personId, gameId, date)


# ---------------------------------------------------------------------------
# RF projection constants
# ---------------------------------------------------------------------------

# Types the tree-safe projection keeps. HIGH_CARD_ID / CONSTANT_PER_PLAYER /
# RAW_IDENTIFIER are dropped.
_RF_KEEP_TYPES = frozenset({
    FeatureType.CONTINUOUS,
    FeatureType.BINARY,
    FeatureType.LOW_CARD_CAT,
})

# Neural (torch) projection routing: dense numeric channels vs embedding channels.
# Unlike RF — which keeps LOW_CARD_CAT as a numeric column and lets trees split on
# it directly — neural models embed EVERY categorical, including low-card ones like
# day_of_week (an ordinal 0-6 integer is a poor encoding for a cyclic category).
# So LOW_CARD_CAT moves from numeric to embedding in the torch view only.
_TORCH_NUMERIC_TYPES = frozenset({FeatureType.CONTINUOUS, FeatureType.BINARY})
_TORCH_EMBED_TYPES = frozenset({FeatureType.LOW_CARD_CAT, FeatureType.HIGH_CARD_ID})

# Dtype filter mirroring the legacy get_feature_columns() exactly: only
# float64 / int64 columns are eligible. (int32/int8/bool/str/datetime are not.)
# Kept verbatim so for_rf() is byte-for-byte equivalent to the legacy filter.
_RF_DTYPE_OK = (np.float64, np.int64, int, float)

# Columns that are honestly typed CONTINUOUS/BINARY but are excluded from RF for
# *leakage / target* reasons — a concern orthogonal to type. These are the raw
# current-game stats, the prediction targets, and the raw home/win flags that the
# legacy get_feature_columns() excluded by name. They are relocated here (out of
# feature_engineering.py) as the "exclusion knowledge" the base now owns.
#
# INVARIANT: no column returned by for_rf() may appear here. The equivalence test
# enforces this against real engineered frames.
_RF_EXCLUDED = frozenset({
    # Raw current-game stats (targets / leakage, not rolling-average inputs)
    'numMinutes', 'points', 'reboundsTotal', 'assists', 'steals', 'blocks',
    'turnovers', 'fieldGoalsPercentage', 'threePointersPercentage',
    'freeThrowsPercentage', 'fieldGoalsMade', 'fieldGoalsAttempted',
    'threePointersMade', 'threePointersAttempted', 'freeThrowsMade',
    'freeThrowsAttempted', 'reboundsDefensive', 'reboundsOffensive',
    'foulsPersonal', 'plusMinusPoints',
    # Prediction targets (TARGETS + MP/PF)
    'MP', 'STL', 'BLK', 'TOV', 'FGM', 'FGA', '3PM', '3PA', 'FTM', 'FTA',
    'OREB', 'DREB', 'AST', 'PF',
    # Raw home/win flags (the engineered is_home / is_win are the model inputs)
    'home', 'win',
})

# Features that lie by name (or whose honest type conflicts with RF behavior) and
# therefore get an explicit type. Each entry carries a one-line reason.
OVERRIDES: dict[str, FeatureType] = {
    # int8 .cat.codes metadata: numeric dtype but categorical semantics.
    'opponent_team': FeatureType.HIGH_CARD_ID,   # opponent identity (~30 vocab); codes are not a number
    'position': FeatureType.CONSTANT_PER_PLAYER,  # target's position; constant within a per-player model
    # Demographic placeholders the legacy RF path still emits as (constant) features.
    # Semantically CONSTANT_PER_PLAYER, but typed CONTINUOUS so for_rf() keeps them
    # and stays equivalent to get_feature_columns(). Revisit in P4 (demographics fix).
    'player_age': FeatureType.CONTINUOUS,
    'nba_experience': FeatureType.CONTINUOUS,
}

# Name sets used by _classify (kept explicit to avoid fragile substring matches).
_RAW_ID_NAMES = frozenset({
    'date', 'gameDate', 'gameDateTimeEst', 'gameId', 'personId',
    'firstName', 'lastName', 'comment',
})
_CONSTANT_NAMES = frozenset({
    'position', 'startingPosition', 'playerteamName', 'playerteamId',
    'age', 'experience',
})


class BaseFeatureSet:
    """Canonical typed base feature set + model projections.

    Args:
        df: DataFrame with engineered features.

    Attributes:
        types: ``{column_name: FeatureType}`` for every column in ``df``.
        vocabs: ``{column_name: {value: id}}`` for LOW_CARD_CAT / HIGH_CARD_ID
            columns. Ids are 1-based over the sorted-unique observed values; id 0
            is reserved for unknown/missing. The base OWNS these maps so model
            artifacts can persist them (fixes the predict-time vocab gap).
    """

    def __init__(self, df: pd.DataFrame):
        self._df = df
        self.types = self._classify(df)
        self.vocabs = self._build_vocabs(df)
        # Projections are fully determined by df at construction and are called
        # per-player (the pooler and ProjectionContext call for_torch on every
        # player). Cache them so those calls are O(1) instead of re-inspecting the
        # frame, and so a long-lived context can release the frame via
        # discard_frame() once vocabs/types/projections are extracted.
        self._torch_proj = self._compute_torch(df)
        self._rf_proj = self._compute_rf(df)

    def discard_frame(self) -> None:
        """Release the retained frame (``_df``).

        Safe once construction is complete: ``types``, ``vocabs`` and the cached
        projections no longer reference it. Long-lived contexts (ProjectionContext's
        cohort base) call this to free a multi-GB frame while keeping cohort-wide
        vocab consistency; ``for_torch``/``for_rf`` serve from cache afterward.
        """
        self._df = None

    # ------------------------------------------------------------------
    # Type inference
    # ------------------------------------------------------------------
    def _classify(self, df: pd.DataFrame) -> dict[str, FeatureType]:
        """Infer a FeatureType for every column: OVERRIDES first, then name
        patterns + dtype + cardinality per the docs/feature_architecture.md taxonomy."""
        types: dict[str, FeatureType] = {}
        for col in df.columns:
            if col in OVERRIDES:
                types[col] = OVERRIDES[col]
            else:
                types[col] = self._infer_type(col, df[col])
        return types

    def _infer_type(self, col: str, series: pd.Series) -> FeatureType:
        lname = col.lower()
        dtype = series.dtype

        # RAW_IDENTIFIER — dates, ids, free text, datetime dtype.
        if col in _RAW_ID_NAMES or pd.api.types.is_datetime64_any_dtype(dtype):
            return FeatureType.RAW_IDENTIFIER
        if col.endswith(('Id', 'ID')):
            return FeatureType.RAW_IDENTIFIER

        # CONSTANT_PER_PLAYER — target's identity/demographics (zero variance in a
        # per-player model). player_age / nba_experience are overridden to
        # CONTINUOUS above to preserve RF equivalence.
        if (col in _CONSTANT_NAMES or lname in ('position', 'startingposition')
                or lname.endswith(('_age', 'experience', '_position'))):
            return FeatureType.CONSTANT_PER_PLAYER

        # LOW_CARD_CAT — small-vocab categoricals that vary per game.
        if (lname == 'day_of_week' or lname.endswith('_bucket')
                or lname in ('season_phase', 'game_type')):
            return FeatureType.LOW_CARD_CAT

        # HIGH_CARD_ID — opponent identity / team-name categoricals.
        if 'teamname' in lname or 'team_name' in lname:
            return FeatureType.HIGH_CARD_ID

        # BINARY — 0/1 flags.
        if (lname.startswith('is_') or 'is_home' in lname
                or lname.endswith('back_to_back') or lname in ('win', 'home', 'b2b')):
            return FeatureType.BINARY

        # Unmatched non-numeric columns are categorical text/identifiers, not
        # continuous. (HIGH_CARD_ID is a drop type, so this is RF-safe; the legacy
        # dtype filter drops these columns regardless.)
        if (pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype)
                or isinstance(dtype, pd.CategoricalDtype)):
            return FeatureType.HIGH_CARD_ID

        # CONTINUOUS — default for real-valued stats/averages.
        return FeatureType.CONTINUOUS

    # ------------------------------------------------------------------
    # Vocab ownership
    # ------------------------------------------------------------------
    def _build_vocabs(self, df: pd.DataFrame) -> dict[str, dict]:
        """Deterministic sorted-unique value->id maps for categorical columns.

        Ids are 1-based (``0`` reserved for unknown/missing). Only LOW_CARD_CAT and
        HIGH_CARD_ID columns get a vocab.
        """
        vocabs: dict[str, dict] = {}
        for col, ftype in self.types.items():
            if ftype not in (FeatureType.LOW_CARD_CAT, FeatureType.HIGH_CARD_ID):
                continue
            values = df[col].dropna().unique()
            try:
                ordered = sorted(values)
            except TypeError:  # unsortable mixed types — fall back to stable order
                ordered = list(values)
            vocabs[col] = {v: i + 1 for i, v in enumerate(ordered)}
        return vocabs

    # ------------------------------------------------------------------
    # Projections
    # ------------------------------------------------------------------
    def for_rf(self) -> list:
        """Tree-safe projection: keep CONTINUOUS/BINARY/LOW_CARD_CAT, drop the rest.

        Behavior-preserving replacement for the manual exclusion list in
        ``get_feature_columns``. A column is kept iff its type is RF-eligible, it
        is not leakage/target-excluded, and its dtype passes the legacy numeric
        filter. Output column order matches ``df`` column order.
        """
        return self._rf_proj

    def _compute_rf(self, df: pd.DataFrame) -> list:
        return [
            c for c in df.columns
            if self.types.get(c) in _RF_KEEP_TYPES
            and c not in _RF_EXCLUDED
            and df[c].dtype in _RF_DTYPE_OK
        ]

    def for_torch(self) -> tuple[list[str], list[str]]:
        """Neural view (P3): type-driven split of the base into dense numeric
        channels and categorical embedding channels. Replaces the hardcoded
        ``seq_cols`` + categorical channels in ``remote_training``.

        Returns a plain tuple ``(numeric_cols, embedding_cols)`` — two ordered
        lists of column names in ``df`` column order. A tuple keeps the contract
        positional and dependency-free; ``sequence_arrays_from_games`` consumes
        it directly (``numeric_cols`` -> dense input, ``embedding_cols`` -> one
        embedded token channel each, in order).

        Routing (the base is the source of truth — NO curation):
          - CONTINUOUS / BINARY, not leakage-excluded, numeric dtype ->
            ``numeric_cols`` (dense input channels).
          - LOW_CARD_CAT / HIGH_CARD_ID, not leakage-excluded ->
            ``embedding_cols``. Neural models embed EVERY categorical — including
            low-card ones like ``day_of_week`` — rather than feeding an ordinal
            integer; the base owns the sorted-unique vocab maps in :attr:`vocabs`
            (id 0 reserved for unknown/missing). This differs from :meth:`for_rf`,
            which keeps LOW_CARD_CAT numeric (trees split on it directly), so
            ``numeric_cols`` equals ``for_rf()`` minus the LOW_CARD_CAT columns.
          - CONSTANT_PER_PLAYER / RAW_IDENTIFIER -> dropped.
          - The same :data:`_RF_EXCLUDED` leakage/target exclusions apply to BOTH
            lists. INVARIANT: no column here may appear in ``_RF_EXCLUDED``.
        """
        return self._torch_proj

    def _compute_torch(self, df: pd.DataFrame) -> tuple[list[str], list[str]]:
        numeric_cols: list[str] = []
        embedding_cols: list[str] = []
        for col in df.columns:
            if col in _RF_EXCLUDED:
                continue
            ftype = self.types.get(col)
            if ftype in _TORCH_NUMERIC_TYPES and df[col].dtype in _RF_DTYPE_OK:
                numeric_cols.append(col)
            elif ftype in _TORCH_EMBED_TYPES:
                embedding_cols.append(col)
        return numeric_cols, embedding_cols

    def for_generalized(self):
        """Generalized view (P4). Base numeric view + identity/demographic embed specs.

        Not implemented in P1 — see docs/feature_architecture.md "Phased plan".
        """
        raise NotImplementedError("P4")