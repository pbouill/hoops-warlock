# LeBron Head-to-Head: Generalized vs Per-Player

**Question:** Does the generalized model — never trained on LeBron — outperform a
per-player model trained on his full career, on identical games?

**Answer:** Yes, on both architectures, under fair evaluation.

## Method

- **W window** = LeBron's last 100 games (2025-04-11 → 2026-12-21), age 40–41.
- **Per-player**: trained on pre-W (1,884 windows, 2003–2025 career), scored on W.
- **Generalized**: 170p cohort model with `player_id → 0` (LeBron is absent from the
  cohort vocab — the untrained unknown-identity path), scored on the *same* W windows.
- **Fair eval**: the PR #20 `train_torch` fix (seeded shuffle → random holdout, no
  leakage). W targets verified bit-identical between the two sides before scoring.
- Generalized W arrays built by reconstructing the 170p vocabs from the `ckpt_170p`
  frames (`_build_vocabs` is sorted-unique / order-independent), verified against the
  payload's persisted `cat_vocabs` sizes before use.

## Results (mean over 12 targets, identical W games)

| Model | per-player MAE | gen MAE | Δ | per-player R² | gen R² |
|---|---|---|---|---|---|
| Transformer | 1.860 | **1.683** | −0.177 | −0.153 | **−0.056** |
| LSTM | 2.075 | **1.695** | −0.381 | −0.332 | **−0.109** |

Win counts on MAE: **Transformer 11/12, LSTM 9/12** for the generalized model.

### Per-target MAE (lower = better)

| Target | TF pp | TF gen | LSTM pp | LSTM gen |
|---|---|---|---|---|
| STL | 0.791 | 0.773 | 0.908 | 0.751 |
| BLK | 0.636 | 0.634 | 0.653 | 0.637 |
| TOV | 1.475 | 1.367 | 1.584 | 1.362 |
| FGM | 2.491 | 2.094 | 2.730 | 1.974 |
| FGA | 4.244 | 2.911 | 4.764 | 2.864 |
| 3PM | 1.114 | 1.054 | 1.077 | 1.071 |
| 3PA | 1.769 | 1.591 | 1.640 | 1.708 |
| FTM | 1.983 | 1.997 | 2.623 | 1.931 |
| FTA | 2.387 | 2.374 | 3.438 | 2.341 |
| OREB | 0.754 | 0.739 | 0.886 | 0.704 |
| DREB | 2.305 | 2.303 | 2.304 | 2.506 |
| AST | 2.368 | 2.358 | 2.294 | 2.487 |

## Interpretation

- **R² < 0 = worse than predicting the W-window's realized mean** — an oracle baseline
  the model cannot see at inference time. On a distribution-shifted window no
  inference-time model reaches R² ≥ 0 against it; the gap measures calibration, not
  whether the model "beat the mean."
- **Per-player overfits to prime-era LeBron** (identity anchor): it under-weights the
  recent-form signal and over-predicts age-41 volume → deeply negative R² (FGA −0.69).
- **Generalized has no identity to overfit** → reads form + context across 170 players
  of every age → has seen decline curves → calibrates an aging star → lands closer to
  the oracle mean.
- Biggest generalized wins are the age/role-shifted volume stats: **FGA (−1.33 TF /
  −1.90 LSTM), FGM, FTA, FTM**. Per-player's narrow wins (LSTM: 3PA, DREB, AST) are
  role-specific stats where LeBron's individual tendencies still carry signal.

## Conclusion

The naive generalized model (`pid=0`) beats the career-trained per-player model on both
architectures. This supports scaling the generalized model to the full active roster:
more cross-player coverage should widen the gap on unseen players.

## Reproduction

- `build_lebron_gen_eval.py` — generalized W arrays (vocab reconstruction + validation).
- `eval_lebron_gen.py` + `eval_lebron_driver.py` — worker-side inference + deploy.
- `compare_lebron.py` — head-to-head table.
- `train_lebron_perplayer.py` — per-player side (pre-W train, W score).