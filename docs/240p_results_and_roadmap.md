# 240p Generalized Model — Results & Forecast Roadmap

**Status:** trained + evaluated. Branch `feat/cohort-redesign-streaming-pooling`.
**Cohort:** 239 active rotation players (top-8/team by recent mpg), 111,762 windows,
572 numeric + 12 categorical channels, float16 payload.
**Eval protocol:** fair random holdout (PR #20) — seeded shuffle (seed 42) → 80/20 split,
fit on train only, early stopping patience=10 keeping best-val weights. The R² eval
(`eval_r2.py`) reproduces this split *exactly* (verified: reproduced MAE == training MAE
to the digit), so R² is scored on the precise val slice the model early-stopped on.

---

## TL;DR

- **The 240p model holds its signal — and now has an honest forecast number.** Random-split
  mean R² = **+0.358** (Poisson transformer; Poisson is the cohort default since #1). The
  trustworthy metric is **#4's temporal split**: train 2003→2025-04, validate the 2025-04→
  2026-12 future window → R² **+0.2926** with MAE *flat* vs random (1.573 vs 1.570). The R²
  drop is lower future-window variance + no leakage, not degradation.
- **The ceiling is stat-specific.** Volume stats carry signal (FGA +0.55, 3PA +0.51,
  AST +0.49); sparse events hit a wall (STL +0.075, BLK +0.168, OREB +0.262). On blocks
  the model's MAE is *109% of the league-average block count* — barely beating a
  mean-guesser in relative terms.
- **Transformer > LSTM on all 12 R² targets** (+0.358 vs +0.306, Poisson random-split;
  +0.2926 vs +0.2368 temporal), consistent with every prior comparison.
- **Roadmap status:** #1 count-aware loss → Poisson is the cohort default (sparse stats lifted:
  BLK +30%, STL +31% relative). #2 calibration shrinkage → **closed** (negative in-distribution
  *and* under shift — slope inverts to ~0.94 on the future window, but α=0.95 recovers only
  +0.0015 R²). #4 temporal split → **done** (honest baseline above). #3 last-10 baseline →
  **done** (transformer beats naive 12/12; LSTM below).

---

## Results

### Training (v4, converged)

| model | early stop | best epoch | best val_loss | artifact |
|---|---|---|---|---|
| transformer | epoch 22 (patience 10) | 12 | 5.3613 | `cohort_generalized_transformer.pt` (607 KB) |
| LSTM | epoch 61 (patience 10) | 51 | 5.7855 | `cohort_generalized_lstm.pt` (466 KB) |

The LSTM was initially truncated at a 50-epoch ceiling (v3: best epoch 42, val_loss
5.8084, *no* early stop). Raising the ceiling to 200 let patience-10 call the stop — it
converged at epoch 61 with a marginally better val_loss (−0.4%). Confirms "epochs aren't
the lever," but the model is now properly converged rather than cut off, so the numbers are
defensible. The transformer early-stops identically regardless of the ceiling.

### Per-target MAE / R² (transformer, 240p val, n=22,352)

| target | MAE | R² | league mean | MAE/mean | MAE/std |
|---|---|---|---|---|---|
| STL | 0.794 | +0.075 | 0.90 | 0.88 | 0.74 |
| BLK | 0.659 | +0.168 | 0.60 | 1.09 | 0.68 |
| TOV | 1.059 | +0.292 | 1.69 | 0.63 | 0.65 |
| FGM | 2.127 | +0.428 | 5.27 | 0.40 | 0.58 |
| FGA | 3.416 | +0.550 | 11.10 | 0.31 | 0.50 |
| 3PM | 0.998 | +0.306 | 1.42 | 0.70 | 0.61 |
| 3PA | 1.714 | +0.514 | 3.92 | 0.44 | 0.52 |
| FTM | 1.723 | +0.364 | 2.55 | 0.68 | 0.58 |
| FTA | 2.051 | +0.379 | 3.23 | 0.64 | 0.58 |
| OREB | 0.908 | +0.262 | 1.15 | 0.79 | 0.62 |
| DREB | 1.820 | +0.402 | 3.93 | 0.46 | 0.59 |
| AST | 1.594 | +0.487 | 3.13 | 0.51 | 0.54 |
| **mean** | **1.572** | **+0.352** | — | — | — |

### Per-target R² — transformer vs LSTM

| target | TF R² | LSTM R² | TF wins |
|---|---|---|---|
| STL | +0.075 | +0.053 | ✓ |
| BLK | +0.168 | +0.099 | ✓ |
| TOV | +0.292 | +0.251 | ✓ |
| FGM | +0.428 | +0.413 | ✓ |
| FGA | +0.550 | +0.537 | ✓ |
| 3PM | +0.306 | +0.283 | ✓ |
| 3PA | +0.514 | +0.469 | ✓ |
| FTM | +0.364 | +0.328 | ✓ |
| FTA | +0.379 | +0.347 | ✓ |
| OREB | +0.262 | +0.230 | ✓ |
| DREB | +0.402 | +0.303 | ✓ |
| AST | +0.487 | +0.286 | ✓ |
| **mean** | **+0.352** | **+0.300** | **12/12** |

---

## Findings

### 1. The MAE jump was eval-set variance, not a regression

240p mean MAE (1.572) is higher than 170p (1.381), but mean R² held (+0.352 vs +0.366).
MAE is absolute; R² normalizes by target variance. The active top-8 cohort plus uncapped
full careers (veterans' erratic young seasons included) is a **higher-variance** eval set,
which inflates absolute error without the model explaining less. R² staying put confirms it:
the 240p model accounts for ~35% of variance, the same ballpark as 170p's ~37%. The −0.014
delta is within cohort-change noise (different players, different val set).

**Lesson:** never compare MAE across cohorts with different target variance. R² (or
MAE/std) is the comparable metric.

### 2. The ceiling is stat-specific, not global

The R² ordering replicates the 170p pattern exactly:

- **Volume stats carry signal:** FGA +0.55, 3PA +0.51, AST +0.49, FGM +0.43, DREB +0.40.
  These are high-count, lower-relative-variance — predictable.
- **Sparse events hit a wall:** STL +0.075, BLK +0.168, OREB +0.262. Low counts,
  high relative variance, mostly zeros. The `MAE/mean` column shows the brutality: on BLK
  the error is 109% of the league-average block count; on STL, 88%. We are near the
  noise floor for these.

This is the same stat-specific ceiling seen at 60p/170p — it is a property of the *task*
(sparse events are genuinely hard), not of cohort size or capacity.

### 3. Capacity / epochs / normalization are all closed

Carried forward from prior A/Bs (see `league_normalization_ab.md`): d64 > d128 > d256
(capacity ✗), transformer converges ~epoch 12 then oscillates (epochs ✗), era normalization
a wash (✗). The remaining levers are **loss function** and **calibration**, not architecture.

---

## Next steps — forecast roadmap

Ranked by how directly they move the weak sparse stats:

### #1 — Count-aware loss (Poisson / negative-binomial)  ← *done — A/B validated*

All 12 targets are counts, but we train on MSE, which assumes Gaussian constant-variance
error. That is exactly wrong for the sparse stats where R² is weakest: low counts have
Var≈Mean (Poisson) or Var>Mean (overdispersed → negative binomial), not constant variance.
A count-aware likelihood targets STL/BLK/OREB directly.

Plan: configurable `loss_type` in `train_torch` (`mse` default → backward-compatible;
`poisson` first, `nb` as the overdispersion refinement). The model output is reparameterized
as a rate (log-link for Poisson); the artifact records the link so `eval_r2.py` maps
predictions back to count scale before MAE/R². Unit-tested; A/B retrain to confirm.

**Honest expectation:** Poisson/NB is the *correct* likelihood for counts, but sparse-event
R² may stay low regardless — the signal is genuinely weak (near noise floor), not merely
mis-specified. Worth trying because it's the right objective; not a guaranteed breakthrough.

**A/B result (240p, same cohort/split/seed 42, only the loss differs; transformer):** the
expectation held — a *targeted* win, not a breakthrough. Poisson lifted exactly the sparse
stats and left the volume stats at noise:

| target | MSE R² | Poisson R² | Δ |
|---|---|---|---|
| STL | +0.075 | +0.098 | **+0.024** |
| BLK | +0.168 | +0.218 | **+0.050** |
| OREB | +0.262 | +0.286 | **+0.024** |
| TOV | +0.292 | +0.292 | ~0 |
| FGM | +0.428 | +0.425 | −0.003 |
| FGA | +0.550 | +0.547 | −0.004 |
| 3PM | +0.306 | +0.305 | ~0 |
| 3PA | +0.514 | +0.513 | ~0 |
| FTM | +0.364 | +0.360 | −0.004 |
| FTA | +0.379 | +0.376 | −0.004 |
| DREB | +0.402 | +0.399 | −0.003 |
| AST | +0.487 | +0.483 | −0.004 |
| **mean** | **+0.352** | **+0.358** | **+0.006** |

Mean R² +0.352 → +0.358 (LSTM +0.300 → +0.306). The gain is concentrated in the three sparse
stats — **BLK +30% relative, STL +31%, OREB +9%** — while the nine volume stats moved ≤0.004
(noise). MAE was flat (1.572 → 1.570): the improvement is explained *variance*, not absolute
error. The tiny uniform −0.003/−0.004 dip on volume stats is the signature of Poisson's
Var=Mean assumption being marginally off for high counts — exactly what negative-binomial
(overdispersion) would recover, but it is negligible against the sparse-stat gains.

**Verdict: #1 validated.** The count-aware likelihood is the right objective for the stats
that were hitting a wall. `poisson` is now the recommended loss for count targets; the
Poisson artifacts are what's live on the worker. Negative-binomial is the optional refinement
if more headroom is wanted.

### #2 — Calibration shrinkage (post-hoc, no retrain)  ← *closed — negative in-distribution and under shift*

Scale predictions toward the mean by an uncertainty factor. Targets R² on shifted/uncertain
windows (the LeBron age-41 distribution-shift failure mode).

**In-distribution result (240p Poisson val, calibration sweep): negative.** The model is already
calibrated in-distribution — there is nothing to shrink. Calibration slope (`true ~ a + b·pred`)
averages **+1.045** (transformer) / **+1.057** (LSTM), slightly *above* 1: predictions are marginally
**under**-dispersed, not overconfident. The global shrinkage sweep `pred' = mean + α·(pred − mean)`
peaks at **α = 1.00** (transformer mean R² +0.3583, LSTM +0.3064); shrinking monotonically degrades
R² (α=0.90 → +0.3540, α=0.70 → +0.3242). Only sliver of value: α=1.05–1.10 trims MAE ~0.4%
(1.5702→1.5645) at neutral R² — not worth deploying. STL (+1.24) / TOV (+1.18) are the most
under-dispersed but signal-bound, so expansion doesn't rescue them either.

**Verdict — #2 closed (both halves negative):** in-distribution shrinkage is a dead end (early
stopping on val already tunes dispersion). The shift-robustness half was measured on #4's temporal
split (future window 2025-04→2026-12): the calibration slope flips to **0.949** (transformer) /
**0.934** (LSTM) — *below* 1, i.e. mildly **overconfident under shift**, exactly the predicted
failure mode. But light shrinkage (α=0.95) recovers only **+0.0015 R²** (+0.2941 vs +0.2926).
#2's hypothesis is directionally confirmed yet negligible in magnitude: calibration shrinkage is
not a lever, in-distribution or under shift. Closed.

### #3 — Last-10 baseline  ← *done — transformer beats naive, LSTM doesn't*

**Baseline:** predict each window's target as the mean of that player's *preceding 10 games'*
raw targets — pure recent form, no learning. Computed in pool order (per-player contiguous,
date-sorted) then reordered by the same temporal argsort, so model and baseline land on identical
val windows. On the future window (2025-04→2026-12) the naive bar is **high**: last-10 mean
R² = **+0.2687** — recent form is genuinely predictive (player stats autocorrelate), strongest on
volume stats (FGA +0.439, 3PA +0.427, AST +0.390), weakest on sparse events (STL +0.005, BLK +0.148).

| | Mean R² | Δ vs last-10 | Wins |
|---|---|---|---|
| **Transformer** | +0.2926 | **+0.0239** | **12 / 12** |
| **LSTM** | +0.2368 | **−0.0319** | 5 / 12 |

**Verdict — the transformer earns its keep, the LSTM doesn't.** The transformer beats pure recent
form on *all twelve* stats (consistently, not just on average: 3PM Δ+0.032, FTA Δ+0.029, FTM Δ+0.027,
OREB Δ+0.021), so +0.2926 is real signal beyond "what did this player do lately" — which retires the
old *"is the model worse than just predicting the mean?"* worry (it beats both the league mean *and*
per-player recent form). The LSTM falls *below* the naive baseline on 7/12 stats — worst on AST
(Δ−0.160), BLK (Δ−0.086), DREB (Δ−0.077), 3PA (Δ−0.058); its +0.2368 is mostly riding player averages.
This sharpens "transformer > LSTM" from *relatively better* to *the only one adding signal*.

### #4 — Temporal-split evaluation  ← *done — honest forecast number*

**Built:** the streaming pooler now emits `window_dates` (int64 target-game date ordinal) +
`window_player_ids` per window; `train_torch split_mode="temporal"` stable-argsorts by date →
train oldest 80% / validate newest 20%, and self-certifies the actual train/val date boundary in
the log + result. 4 tests (no-leakage via shuffled dates, window_dates-required, invalid-mode,
random-backcompat); 20 green, ruff + ty clean.

**Result (240p Poisson, re-pooled 111,810 windows):** self-certified boundary — train 89,448
`[2003-11-18 .. 2025-04-25]`, val 22,362 `[2025-04-25 .. 2026-12-23]`. The model predicts the
most recent ~20 months from 21.5 years of prior data, zero near-duplicate leakage.

| | Random split | Temporal split | Δ |
|---|---|---|---|
| Transformer R² | +0.358 | **+0.2926** | −0.065 |
| LSTM R² | +0.306 | **+0.2368** | −0.069 |
| Transformer MAE | 1.570 | **1.573** | +0.003 (flat) |

**Honest read:** MAE is *flat* — absolute forecast error on the true future window is essentially
identical to the random holdout. The R² drop is mostly **not** degradation: the future window is a
concentrated recent period with lower target variance than an all-era random holdout (the same error
explains less of a smaller SS_tot), and the random holdout was mildly optimistic (leakage).
**+0.2926 is the trustworthy "predict the future" number** — the model explains ~29% of variance on
unseen recent games. Both models early-stopped at epoch 13 (the future window is genuinely harder
to fit). This temporal split is also the honest shifted eval set that finally made #2 measurable.

---

## Reproduction

```bash
# Train (converged; EPOCHS=200 in generalized_worker_training.py, payload reused):
cd /home/hermes/work/hoops-warlock
env -u PYTHONPATH HW_PAYLOAD=/home/hermes/work/hoops-experiments/payload_240p.npz \
  uv run python /home/hermes/work/hoops-experiments/run_generalized_training.py

# R² eval (reproduces the train split exactly; prints MAE/R²/MAE-mean/MAE-std per target):
env -u PYTHONPATH uv run python /home/hermes/work/hoops-experiments/eval_driver.py
```

Logs: `train_240p_v4.log` (converged retrain), `train_240p_v3.log` (capped baseline).

## Related docs

- [`cohort_redesign_and_streaming_pooling.md`](cohort_redesign_and_streaming_pooling.md) — how the 240p cohort + payload were built.
- [`league_normalization_ab.md`](league_normalization_ab.md) — normalization A/B (wash) + scaling-question closure.
- [`payload_precision.md`](payload_precision.md) — float16 lossless; int8 costs ~1.2%.
- [`height_weight_ab.md`](height_weight_ab.md) — height/weight A/B verdict.