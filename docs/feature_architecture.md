# Feature Architecture: Typed Base + Model Projections

_Status: agreed design (2026-12-19). P1 (base registry + RF projection) is the first build step. Branch: `wire-designed-features`. See `feature_audit.md` for the current-state analysis that motivates this._

## Principle

One canonical **base feature set**, each feature **type-annotated**. Every model path is a thin **projection** — a derived view of the base — never an independent feature list. You manage the base (typing rules + projection mappings); new features auto-classify if they follow naming conventions. The base is immutable/canonical; projections derive views (projection, not in-place mutation).

Today the three paths have diverged: per-player torch hardcodes a 13-column `seq_cols`, per-player RF uses a hand-maintained exclusion list in `get_feature_columns`, and the generalized model uses a separate tokenization pipeline. This architecture unifies them under one typed base so feature management concentrates in one place.

## Feature type taxonomy

| Type | Meaning | Examples |
|---|---|---|
| `CONTINUOUS` | real-valued stat/average | points, last-10 stats, win_pct, team_*_avg, days_rest |
| `BINARY` | 0/1 flag | is_home, back_to_back, is_win |
| `LOW_CARD_CAT` | categorical, small vocab, varies per game | day_of_week(7), season_phase(4), *_bucket |
| `HIGH_CARD_ID` | categorical ID, larger vocab | opponent_team(~30), team |
| `CONSTANT_PER_PLAYER` | zero variance within a per-player model | target's player_id, position, age, experience, own team |
| `RAW_IDENTIFIER` | never a feature | personId, gameId, date |

## Projection contract

The base exposes one projection per model path. Each is a pure function of the type taxonomy — stable, small, and the only place treatment rules live:

- **`for_rf() -> list[str]`** — tree-safe view. Keep `CONTINUOUS`, `BINARY`, `LOW_CARD_CAT` (one-hot at fit time); drop `HIGH_CARD_ID`, `CONSTANT_PER_PLAYER`, `RAW_IDENTIFIER`. Replaces the manual exclusion list in `get_feature_columns`.
- **`for_torch() -> (numeric_cols, {cat_name: vocab_size})`** — neural view. `CONTINUOUS`/`BINARY` → numeric; `LOW_CARD_CAT`/`HIGH_CARD_ID` that vary per game → embedding token channels with base-owned vocab; `CONSTANT_PER_PLAYER`/`RAW_IDENTIFIER` → drop. Replaces hardcoded `seq_cols` + `CAT_CHANNELS`.
- **`for_generalized() -> (numeric_cols, identity_embed_specs)`** — base numeric view + the identity/demographic features the generalized model embeds (`player_id`, `position`, `age`, `experience`, `role`, `usage`, `injury`, `team`). The embedding *layers* live in the model (`transformer_model.py`); the base only flags which columns are identity-type. Generalized is therefore base-projection **plus** a model-side embedding stack — not a pure wrapper.

## BaseFeatureSet design

```python
class FeatureType(Enum): ...

class BaseFeatureSet:
    def __init__(self, df: pd.DataFrame):
        self.types  = self._classify(df)      # inference + OVERRIDES
        self.vocabs = self._build_vocabs(df)  # base OWNS categorical vocab maps

    def for_rf(self) -> list[str]: ...
    def for_torch(self): ...                   # P3
    def for_generalized(self): ...             # P4
```

- **Typing**: inferred from name patterns + dtype + cardinality (`is_*`→BINARY, `*_pos_*`/`*_bucket`→LOW_CARD_CAT, `*Id`/`personId`→RAW_IDENTIFIER, numeric+high-card→HIGH_CARD_ID, constant-within-player→CONSTANT_PER_PLAYER). A small `OVERRIDES: dict[str, FeatureType]` handles features that lie by name.
- **Vocab ownership**: the base builds + owns categorical vocab maps (sorted-unique value→id, 0 reserved for unknown). Artifacts carry the base's vocab → fixes the predict-time vocab-persistence gap (remote predict no longer depends on the caller re-deriving it).
- **Keep-base-management-minimal**: maintain the *typing rules + projections* once (small, stable). New features following convention auto-classify; only naming-convention edge cases need an OVERRIDES entry.

## Guardrails

- **Equivalence test (P1 contract)**: `for_rf()` must produce output **identical** to the current `get_feature_columns()` on real + synthetic engineered frames (same columns, same order). This is the behavior-preserving guarantee — RF training is unchanged; only the *source* of the feature list moves to the base.
- **Typing validation test**: assert key features land in the expected type, and that no projection silently drops or leaks a column.

## Phased plan

- **P1** — `feature_registry.py`: `FeatureType` + `BaseFeatureSet` (`_classify`, `_build_vocabs`, `for_rf`) + equivalence/typing tests. `get_feature_columns` delegates to `for_rf()` once equivalence is proven. `for_torch`/`for_generalized` stubbed. Behavior-preserving.
- **P2** — RF view formalized (falls out of P1's delegation; one-hot handling at fit time).
- **P3** — torch view: `for_torch()` replaces hardcoded `seq_cols`/`CAT_CHANNELS`; rework `sequence_arrays_from_games`. **Open fork:** curated core vs full base for torch input width.
- **P4** — generalized view + demographics bulk-load fix (prerequisite for age/experience embeddings).

## Open forks

1. **Torch input width (P3)**: curated core (box-score + last-10 + team/game context + top-n *stats*) vs full base. Overfit risk at ~2k games/player favors curated; decide empirically before P3.
2. **Demographics (P4)**: `load_player_demographics` bulk-load must land before generalized age/experience embeddings can train (currently `player_demographics=None`).