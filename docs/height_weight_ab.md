# Height/Weight Feature A/B — cohort-val result (wash)

**Date:** 2026-12-23 · **Branch:** `feat/height-weight-features` (bad1885, unmerged) · **Payload:** `payload_170p_hw.npz`

## Question
Do player height/weight features improve the generalized model's prediction accuracy?

## Change
- **Top-n context (all models):** +32 numeric `top{N}_{i}_height` / `top{N}_{i}_weight` → 540→572 features.
- **Generalized target:** +2 context channels `height_bin` (//2", cap 45), `weight_bin` (//10 lbs, cap 35) → context 4→6, cat 10→12.
- Loader `_get_player_height_weights` (nba_players → players fallback), 6,828 entries; missing → 0.

## Setup (clean A/B)
Same 170-player cohort, same d64 / patience-10 / fair-eval / seed-42 config. Only variables: +32 numeric + 2 context channels. Retrain `proc_0d3a1f070af4` vs baseline `proc_524c6eeea8c4`.

## Result — cohort-val MAE
| Model | Baseline (540) | h/w (572) | Δ | val_loss (base → h/w) |
|---|---|---|---|---|
| Transformer | 1.381 | 1.372 | −0.65% | 4.251 → 4.166 |
| LSTM | 1.395 | 1.496 | +7.3% | 4.404 → 4.756 |

Per-target:
- **Transformer** better on 7/12 (3PM −3%, FTM −2.9%, AST −1.6%, FTA −1.8%, 3PA −1.2%, FGA −0.7%, TOV −0.3%), worse on BLK +9% (sparse/noisy) + OREB +0.8%, tie STL/FGM/DREB.
- **LSTM** worse on 11/12 (3PA +25%, BLK +17%, OREB +15%, DREB +10%, AST +8%) — but **early-stopped at epoch 25 (val 4.756) vs baseline 50 epochs (4.404)**: an undertrained, confounded run.

## Conclusion
**Wash on cohort-val.** No clear win. The transformer's −0.65% is within single-seed noise; the LSTM's +7.3% is confounded by early stopping. Since the transformer (same features, same seed) improved, height/weight is not inherently harmful — the LSTM degradation is a training-dynamics artifact, not a clean signal.

## Likely explanation (cohort-val — unseen-player case tested below)
The generalized model has a **pid embedding** — for all 170 *trained* players, identity (including height/weight) is already encoded. Cohort-val holds out *windows from trained players*, so height/weight is redundant there and structurally cannot show its value. Its real payoff should be for **unseen players** (pid=0 generic), e.g. the LeBron head-to-head — **not tested by this A/B**.

## Caveats
- Single seed → cannot separate the height/weight effect from training noise; the LSTM early-stop confound is unresolvable without a re-run.
- h/w payload had 72,361 windows vs baseline 72,342 (19-window data drift, 0.026%, negligible).
- h/w R² was not logged (MAE only).
- The retrain overwrote the baseline model artifacts on the worker (`/work/models/`); baseline MAE/R² are logged, so the comparison holds.

## LeBron head-to-head (unseen-player test) — also negative

Cohort-val can't see height/weight's value (pid embedding covers trained players), so the real test is an *unseen* player: score the h/w models over LeBron's W window (last 100 games, 2025-04-11..2026-12-21) — the identical eval set as the baseline head-to-head (`TARGETS_MATCH_PERPLAYER=OK`, `pid=0`, `height_id=40`, `weight_id=25`).

| Model (LeBron W) | Baseline gen | h/w gen | Δ MAE | per-player |
|---|---|---|---|---|
| Transformer MAE | 1.683 | 1.709 | **+1.5%** ✗ | 1.860 |
| Transformer R² | −0.056 | −0.097 | worse | −0.153 |
| LSTM MAE | 1.695 | 1.774 | **+4.7%** ✗ | 2.075 |
| LSTM R² | −0.109 | −0.153 | worse | −0.332 |

- **Transformer:** mixed per-target (6 better, 5 worse, 1 tie), net +1.5% — within noise.
- **LSTM:** worse on 11/12 (AST +0.51, FGA/3PA +0.15) — consistent with its cohort-val degradation; the h/w LSTM early-stopped undertrained (epoch 25) and that carries through to the unseen player.
- Generalized still beats per-player on both architectures; h/w only narrowed the gap slightly.

**Verdict: height/weight did not help the unseen-player case either.** The hypothesis (height/weight supplies identity signal where pid=0 is generic) is not supported. Why: the target h/w context channels are *constant per player* — zero variance within LeBron's window — so they shift his prediction level but never improve game-to-game discrimination, and the "average tall player" prior learned from the cohort doesn't fit a specific age-41 LeBron.

## Closure
Height/weight is **not a lever** — not on cohort-val (trained players: wash), not on LeBron W (unseen player: slightly worse). It joins capacity ✗, epochs ✗, cohort-size ✗, normalization ✗. The feature-set question is closed; the ceiling remains data/task-bound. Branch `feat/height-weight-features` does not earn a merge.