# League-Baseline Normalization A/B — tested and reverted

**Decision:** era-drift normalization (per-game ratio to prior-season league
averages) was implemented, A/B-tested against the raw-feature baseline on the
generalized cohort model, and **reverted**. It produced no measurable improvement
on MAE, R², or MAE/league-mean. This record exists so the question stays closed
and nobody re-runs it without new information.

## Motivation

Two observations prompted the test:

1. **Raw MAE is scale-confounded.** Steals average ~0.7/game, field-goal attempts
   ~8.4/game. A raw MAE of 0.7 is ~100% error on STL but ~8% on FGA, so raw MAE
   cannot be compared across stats without scaling to league averages.
2. **Era drift is real.** Between 1996-97 and 2026-27 the league 3PA rate roughly
   doubled (0.21 → 0.44 of FGA) and pace fell ~9% (24.1 → 21.9 possessions/min).
   The same raw stat means different things in different eras.

Hypothesis: normalizing stat signals to era-local league averages — "how many
times the league average was this player at this stat, last season" — would strip
the era confound and improve the generalized model.

## What was built (since reverted)

- `hoops_warlock/league_normalization.py` — prior-season ratio normalization. For
  each game in season S it joins the league baseline for season S−1 (strictly
  backwards-looking, leak-clean) and emits `stat / baseline` ratios.
- An opt-in `engineer_features(..., league_baselines=...)` hook that adds `*_norm`
  columns *alongside* (never replacing) the raw features.
- `precompute_league_baselines.py` (hoops-experiments) — one pass over the Kaggle
  game logs producing `league_baselines.parquet` with per-game and per-36 bases
  for every stat, era-floored at 1996-97 (pre-1980 data is degenerate: no 3PA,
  unrecorded stats read as zero).
- Net effect: **+154 `*_norm` channels** (150 last-10 + 14 last-season, minus 10
  plus-minus columns — see the bug below), lifting the payload from 540 to 694
  numeric features.

## A/B setup

Identical on both arms except the feature count:

- Same 170-player cohort, garbage-filtered (preseason/all-star rows excluded;
  `gameLabel`/`gameSubLabel`/`seriesGameNumber` dropped; `gameType` kept).
- Same 72,342 windows; same split (seed 42 → shuffle → 57,874 train / 14,468 val
  random holdout).
- Same config: d_model=64 transformer + LSTM, patience=10 early stopping,
  50-epoch cap.
- Arms: **baseline** = 540 raw features; **normalized** = 540 raw + 154 `*_norm`
  = 694.

## Results

### MAE (lower is better)

|            | baseline (540) | normalized (694) | Δ      |
|------------|----------------|------------------|--------|
| transformer mean | 1.381      | 1.378            | −0.2%  |
| LSTM mean        | 1.395      | 1.403            | +0.6%  |

Per-target (transformer). Seven targets ticked down, five up; every move is inside
the ±5% band this task shuffles on its own:

| stat | base  | norm  | Δ%    | | stat  | base  | norm  | Δ%    |
|------|-------|-------|-------|-|-------|-------|-------|-------|
| STL  | 0.699 | 0.684 | −2.1  | | FTM   | 1.404 | 1.375 | −2.1  |
| BLK  | 0.535 | 0.562 | +5.0  | | FTA   | 1.694 | 1.652 | −2.5  |
| TOV  | 0.880 | 0.901 | +2.4  | | OREB  | 0.852 | 0.866 | +1.6  |
| FGM  | 1.904 | 1.902 | −0.1  | | DREB  | 1.636 | 1.645 | +0.6  |
| FGA  | 3.108 | 3.093 | −0.5  | | AST   | 1.319 | 1.353 | +2.6  |
| 3PM  | 0.917 | 0.897 | −2.2  | | 3PA   | 1.622 | 1.607 | −0.9  |

### R² (higher is better)

|            | baseline (540) | normalized (694) |
|------------|----------------|------------------|
| transformer mean | +0.366   | +0.367           |
| LSTM mean        | +0.341   | +0.342           |

Per-target R² is identical within the baseline's rounding, and the ordering is
preserved exactly — FGA (+0.58), 3PA (+0.52), AST (+0.50) on top; STL (+0.11),
BLK (+0.21), OREB (+0.28) at the bottom. Normalization did not rearrange which
stats are learnable.

### MAE / league-mean

Same wash (BLK 1.12 → 1.17, FGA 0.37 → 0.37, STL 0.97 → 0.95).

## The plus-minus bug (durable lesson)

The first normalized run trained to **all-NaN losses while still reporting
`TRAINING_OK`**. Root cause: `plusMinusPoints` is a *centered* stat — its league
mean is ~0 by construction (each game's +/- cancels league-wide). Ratio
normalization divides by that ~1e-5 baseline, producing values near 660,000 that
overflow float16 (max 65,504) to `inf` and poison the input from epoch 1.

Two fixes, both kept as durable guards even though the module itself was reverted:

1. **Exclude centered stats from ratio normalization.** Ratio normalization is only
   well-posed for stats with a positive, non-degenerate league mean; centered stats
   need z-score `(raw − mean) / std` instead. `plusMinusPoints` was removed from the
   normalizer's stat map.
2. **Finiteness guards at three points** — at repool (fail before writing the
   payload), at worker input (fail before training on non-finite data), and at
   worker output (fail rather than report `TRAINING_OK` on non-finite MAE). The
   silent-failure mode is structurally closed.

## Decision: revert

Era-drift normalization moved nothing on any metric. That closes the last lever in
the generalized model's scaling question:

| lever                        | result                                              |
|------------------------------|-----------------------------------------------------|
| capacity (d64→d128→d256)     | d64 optimal; d128 +1.9%, d256 +14.9% (overfit)      |
| epochs (longer training)     | plateau ~epoch 12; the oscillation *is* the ceiling |
| cohort size (60→170 players) | no clean gain (+4.2% MAE, confounded by simultaneous data-cleaning + embedding changes) |
| **era normalization (this)** | **wash on MAE, R², and MAE/mean**                   |

The ceiling is **stat-specific signal**, not representation. The model explains
variance in volume stats (FGA/3PA/AST, R² ~+0.50–0.59) and pins at the noise floor
on sparse-event stats (STL/BLK/OREB, R² ~+0.10–0.28). No feature-side rescaling
changes that, because the binding constraint is the target's signal-to-noise
ratio, not the era or scale of the inputs.

Carrying 154 channels + a module + a baseline-table dependency for a measured zero
violates the "no orphaned scaffold" principle. Reverted: `league_normalization.py`,
its tests, and the `engineer_features` hook are removed; `feature_engineering.py`
is back to HEAD. Full suite returns to 27 passing.

## What was kept

Both fixes live in `remote_training.py` and stand independently of normalization:

- **`train_torch` fair-eval fix** — the merged version built the dataloader over the
  whole dataset, trained on all of it, and "validated" on the last 20% (which was
  in the training set), contaminating every reported NN MAE. Now: seeded shuffle →
  random holdout, fit on the train slice only, held-out val eval, patience-based
  early stopping keeping best weights.
- **Pooling refactor** — `generalized_arrays_from_cohort` pre-allocates and fills
  per player (1× peak memory) instead of list+concatenate (2× peak). This is what
  makes large-feature pooling fit on the 8 GB host at all.

## Reproducibility

The experiment artifacts remain in `~/work/hoops-experiments/` (not part of the
repo): `precompute_league_baselines.py`, `league_baselines.parquet`,
`build_170p_payload.py` (HW_NORM path), `repool_170p.py`, `eval_r2.py`. Re-running
the A/B would require restoring `league_normalization.py` + the `engineer_features`
hook; the HW_NORM build path is defunct until then.