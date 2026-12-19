# Per-Player vs Generalized Feature Audit

_Generated 2026-12-19 against branch `wire-designed-features` @ `ce05648`. Sources: `hoops_warlock/feature_engineering.py`, `hoops_warlock/remote_training.py`, `hoops_warlock/transformer_model.py`, `hoops_warlock/tokenization.py`._

## Executive summary

1. **There are three model paths, and they consume three *different* feature representations.** They are NOT "essentially the same":
   - **Per-player torch** (TransformerModel/LSTMModel): 13 numeric `seq_cols` + **2 embedded** categoricals. Lean.
   - **Per-player RF**: all **556** engineered features via `get_feature_columns`. No embeddings (trees split on raw values).
   - **Generalized** (FantasyBasketballTransformer): ~**17 embeddings** (PlayerEmbedding + GameContextEmbedding) + Layer-1 predicted-stats projection. Rich, but a different representation (tokens/embeddings, not the engineered column set).
2. **Per-player torch is information-poorer than per-player RF.** Torch never sees top-n, h2h, last-10, variance, team `win_pct`, or `game_num` — all of which RF uses.
3. **Your hypothesis is confirmed:** the generalized model carries **game-context** features that are *not* player identity and therefore belong in per-player models too — most notably **`season_phase` (game type)**, which is **absent from both per-player paths** even though `gameType` sits unused in the raw data. Also `games_played_bucket` and `team_record_bucket` (torch lacks both; RF has only the raw continuous forms).
4. **Player-identity/demographic embeddings are correctly generalized-only.** `player_id`, `position`, `age`, `experience` are constant within a per-player model (zero variance = zero signal). Your "generalized just adds demographics/position" intuition is right for *those* — the misalignment is in the *game-context* features, not the identity ones.

---

## 1. Per-player torch model — the embedding path

`sequence_arrays_from_games` (remote_training.py) consumes:

| Feature | Kind | Treatment | Notes |
|---|---|---|---|
| points, reboundsTotal, assists, steals, blocks, turnovers, MP | continuous | **numeric** | the box-score signal |
| team_pts_avg, team_reb_avg, team_ast_avg | continuous | **numeric** | team context (3 of them) |
| days_rest | integer | **numeric** | generalized *buckets* this (see gap) |
| is_home | binary | **numeric** | 0/1; embedding a bit is redundant |
| back_to_back | binary | **numeric** | 0/1 |
| **opponent_team** | categorical (~30) | **EMBEDDING** | Task 2; vocab = max_id+1 |
| **day_of_week** | categorical (7) | **EMBEDDING** | Task 2; vocab 7 |

**Embedded: 2. Numeric: 13. Everything else in the 556-set is invisible to torch.**

## 2. Per-player RF model — no embeddings

`rf_arrays_from_games` → `get_feature_columns` → **556 features**, all fed as numeric/one-hot (trees don't embed):

| Group | Count | Kind |
|---|---|---|
| raw_last_10 (incl DNP) | 166 | continuous |
| last_season_avg | 14 | continuous |
| variance / std / trend | 15 | continuous |
| h2h (own + opp, n=5) | 80 | continuous |
| team_context | 16 | continuous (incl **win_pct** = team record) |
| opp_context | 16 | continuous |
| top-n teammate | 120 | 80 continuous stats + 40 position one-hot |
| top-n opponent | 120 | 80 continuous stats + 40 position one-hot |
| temporal/categorical | 9 | day_of_week(+sin/cos), days_rest, back_to_back, game_num, is_home, is_win |
| **total** | **556** | |

Note: `opponent_team` and `position` are int8 `.cat.codes` metadata → explicitly excluded (not features). RF has **no season_phase/game_type** either.

## 3. Generalized model — embedding-rich

**PlayerEmbedding (8):** player_id(500), team(30), position(5), injury_status(6), age_bucket(10), experience_bucket(8), role_bucket(4), usage_bucket(5).

**GameContextEmbedding (9):** home_team(30), away_team(30), day_of_week(7), **season_phase(4)**, **games_played_bucket(10)**, **team_record_bucket(8)**, **days_rest_bucket(6)**, back_to_back(2), home_away(2).

**StatsPredictionEmbedding:** Linear projection of Layer-1 *predicted* teammate/opponent stats (6 stats + 6 confidence) — the generalized model's substitute for raw top-n columns.

## 4. Unified matrix — each conceptual feature across paths

| Conceptual feature | Per-player torch | Per-player RF | Generalized | Verdict |
|---|---|---|---|---|
| box-score stats (pts/reb/ast/stl/blk/tov/MP) | numeric | numeric (last-10 etc.) | targets + Layer-1 | aligned |
| team averages (pts/reb/ast) | numeric | team_ctx | (Layer-1) | torch/RF ok |
| days_rest | numeric (raw int) | numeric | **days_rest_bucket emb(6)** | torch un-bucketed |
| is_home / home_away | numeric binary | numeric | emb(2) | covered |
| back_to_back | numeric binary | numeric | emb(2) | covered |
| day_of_week | **emb(7)** | numeric + sin/cos | emb(7) | covered |
| opponent_team | **emb(~30)** | opp_ctx | home/away_team emb(30) | covered |
| **season_phase / game type** | **ABSENT** | **ABSENT** | **emb(4)** | **GAP — both per-player paths** |
| **games_played** | **ABSENT** | game_num (raw) | games_played_bucket emb(10) | **GAP in torch** |
| **team_record** | **ABSENT** | win_pct (continuous) | team_record_bucket emb(8) | **GAP in torch** |
| position | absent (constant, excluded) | absent (excluded) | emb(5) | correctly generalized-only |
| age / experience (demographics) | absent | absent | age_bucket emb(10) / experience_bucket emb(8) | generalized-only; **needs demographics-load fix** |
| injury_status / role / usage | absent | absent | emb(6)/emb(4)/emb(5) | generalized-only (player state) |
| top-n teammate/opponent stats | **ABSENT** | 240 cols | teammate/opponent tokens + StatsPredictionEmb | different mechanism |
| h2h | ABSENT | 80 | absent | RF-only |
| last-10 / last-season / variance | ABSENT | 195 | absent | RF-only |

## 5. Gap analysis (the answer to your question)

**Belongs in per-player but missing (game-context, not identity):**
- **`season_phase` / game type** — the clearest gap. `gameType` (Regular/Playoff/PlayIn/Preseason) is in the raw parquet, the generalized model embeds it (`SeasonPhaseTokenizer`), and **neither per-player path uses it**. Playoff games genuinely shift production. Cheap to add (low cardinality → one-hot or emb(4)).
- **`games_played_bucket`** — torch has nothing; RF has raw `game_num`. Generalized embeds the bucket. Early-season vs late-season form differs.
- **`team_record_bucket`** — torch has nothing; RF has continuous `win_pct`. Generalized embeds the bucket.
- **`days_rest_bucket`** — optional: per-player uses raw integer; generalized buckets it. Bucketing is a mild improvement, not a hole.

**Correctly generalized-only (NOT gaps):** player_id, position, age, experience, role, usage, injury_status — constant or player-state within a per-player model. Your "generalized adds demographics/position" framing is right for these.

**The deeper misalignment:** per-player torch (13+2) and per-player RF (556) are not the same model's feature set, and generalized is a third representation again. If the intent is "per-player and generalized share a base feature set, generalized adds identity/demographics," that intent is **not currently realized** — torch would need a `seq_cols` expansion to approach parity with RF, and generalized uses tokens/embeddings rather than the engineered columns at all.

## 6. Recommendations

1. **Wire `gameType` → season_phase into per-player** (both RF as one-hot and torch as an emb(4)/one-hot channel). Highest value, lowest cost, currently unused signal.
2. **Add `games_played_bucket` + `team_record_bucket` to per-player torch** (RF already has the raw forms; bucket them as generalized does).
3. **Decide the torch feature scope:** keep lean (13+context) or expand `seq_cols` toward the 556-set. This is the architectural fork — it determines whether top-n/h2h/last-10 ever reach the per-player neural models.
4. **Keep player identity/demographics generalized-only** (correct as-is); fix the demographics bulk-load when the generalized pipeline is built.
5. **Reconcile the three representations** if "essentially the same" is the goal — otherwise document that per-player-torch, per-player-RF, and generalized intentionally differ.