# Payload Precision: float16 Storage Decision

_Status: decided (2026-12-22), pending implementation in the full-roster scaling path. Evidence: dtype sensitivity check on the 60-player cohort payload (`hoops-experiments/dtype_sensitivity_worker.py`). Informs the full-roster (~387 players) generalized-training build._

## Context

Full-roster generalized training pools ~387 active players into one payload. As float32 the numeric sequence array alone is ~4.6 GB — larger than the build host's free root disk (~4.1 GB). The payload must shrink without hurting accuracy. Two independent levers were considered: **storage dtype** (how the payload is saved/transferred) and **compute precision** (what dtype the training math runs in). This note records the storage decision and the compute-precision stance.

## Methodology

The dtype sensitivity check took the 60-player cohort payload (33,184 windows × 10 games × 540 numeric channels, float32), produced **float16** and **per-channel int8** variants, **dequantized each back to float32**, then trained Transformer + LSTM under the *identical fair-eval regime* as the float32 baseline (seed=42 shuffle → random 20% holdout, fit on train slice only, patience=10 early stopping). Because both variants are dequantized before training, this isolates **storage-compression** accuracy cost from training precision.

## Findings

Mean validation MAE across the 12 targets (lower is better):

| model | float32 | float16 | Δ | int8 | Δ |
|---|---|---|---|---|---|
| transformer | 1.3258 | 1.3237 | −0.16% | 1.3417 | +1.19% |
| lstm | 1.3602 | 1.3616 | +0.10% | 1.3642 | +0.30% |

- **float16 is lossless** — within run-to-run noise of float32 (marginally better on transformer; ≤ float32 on 7/12 transformer targets).
- **int8 costs ~1.2%** (transformer) / ~0.3% (lstm), concentrated in the shooting/turnover cluster: 3PA +0.041, FGA +0.038, 3PM +0.036, TOV +0.023. Round-trip max error 6.85 on the widest channel (~3000-min cumulative minutes → ~12-unit int8 steps); float16's relative precision is ~6× finer there.
- **Everything is within noise**: int8/transformer's `best_val_loss` (4.0379) is actually *lower* than float32's (4.0600) despite higher MAE — the stopping metric and MAE disagree, the signature of variants that differ only by noise.

Payload size (numeric sequences dominate):

| dtype | 60p | full-roster (~6.4×) | fits root (4.1 GB free)? |
|---|---|---|---|
| float32 | 717 MB | ~4.6 GB | ✗ |
| **float16** | 358 MB | **~2.3 GB** | ✓ |
| int8 | 179 MB | ~1.1 GB | ✓ (headroom) |

## Decision

1. **Storage dtype → float16.** Halves the payload (full-roster ~2.3 GB, fits root without streaming), is lossless on this data, and needs no per-channel calibration. **Default for full-roster builds.**
2. **int8 → rejected for now.** Buys another 2× (~1.1 GB) for a ~1% transformer MAE cost plus per-channel scale/zero-point machinery. Revisit only if payload size becomes hard-bound.
3. **Compute precision → stay float32 for now.** See below.

## Compute precision (mixed precision): deferred, not rejected

The check dequantizes to float32 before training; it does *not* test training in reduced precision. Mixed precision (bf16/fp16 autocast + fp32 master weights) was considered and **deferred**, because for this workload it is not the binding lever:

- **The model is small** (d_model=64, ~600–800K params). Tensor cores — which accelerate fp16/bf16 matmuls — pay off at larger widths (d_model ≥ 128–256); at 64 the attention/FFN matmuls are small and utilization is low, so the run is overhead/utilization-bound, not compute-bound. Expected speedup is modest.
- **The task is noise-bound** (R² ≈ 0 ceiling). Reduced precision cannot improve accuracy; we are already at the ceiling.
- **Batch-32 activations are small.** fp16/bf16 activation-memory savings are negligible; the real memory pressure is the dataset resident in RAM, which float16 *storage* + streaming already address.
- **Stability cost.** fp16 requires gradient scaling; even bf16 adds machinery to runs that already converge cleanly (60p transformer/LSTM both early-stopped without incident).

**Update (2026-12-22) — the architecture sweep settled it:** d128 (+1.94%) and d256 (+14.86%) were both tested on the generalized path and are *worse* than d64 (overfitting). Since we should not scale the model, there is no larger model to accelerate — **mixed precision is moot for this workload.** Revisit bf16 only if a future workload genuinely requires a larger model (this one does not).

**Do not train directly on int8/quantized data.** int8 *storage* already costs ~1%; training *on* quantized data (QAT or int8 kernels) is far more complex and risky for a noise-bound task, with no accuracy upside.

## Architecture scaling (tested 2026-12-22): capacity is not a lever

### The test

Question: does a larger model improve the *generalized* (cross-player) path, or is the noise ceiling data/task-bound? Prior capacity evidence was per-player only — a Dec-19 speed sweep (d64/L2 → d256/L4) that measured GPU throughput, where every size scored R²≈0 on accuracy. This test varied **width** on the generalized path under the fair-eval regime.

- **Payload**: the 60-player cohort payload (33,184 windows × 10 games × 540 numeric channels, float32), persisted at `/work/payload.npz` (bind mount; survived container teardown, size-verified 752,879,724 B — no redeploy needed).
- **Sweep**: TransformerModel at d_model ∈ {64, 128, 256}, with **nhead=4 and num_layers=2 held fixed** — a single-variable *width* test. Depth was not varied (caveat below).
- **Regime**: identical to the baseline — seed=42 shuffle → random 20% holdout, fit on train slice only, patience=10 early stopping, epochs ≤ 50, batch 32. `remote_training.py` was redeployed from the working tree so the *fixed* `train_torch` (shuffle-before-split + early stop) was guaranteed.
- **Sanity check**: d64 reproduced the prior baseline exactly (best_val_loss 4.0600, per-target MAE identical, mean 1.3257 vs 1.3258) — a true apples-to-apples comparison.
- **Harness**: `hoops-experiments/arch_scaling_worker.py` (worker-side sweep; per-config try/except so one failure cannot lose the rest) + `arch_check.py` (driver: verify payload → redeploy module → submit). ~50 min total.

### Results

| config | mean MAE | Δ vs d64 | best_val_loss | best epoch | wall |
|---|---|---|---|---|---|
| **d64** | **1.3257** | baseline | 4.0600 | 12 | ~10 min |
| d128 | 1.3514 | +1.94% | 4.0329 | 36 | ~21 min |
| d256 | 1.5228 | +14.86% | 4.7355 | 19 | ~14 min |

- **d256 overfits**: val_loss rose after epoch ~19 (4.79→4.82); best_val_loss (4.7355) far worse than d64's (4.0600); worse on **all 12 targets**, led by 3PA (+0.571, 41%), DREB (+0.320), AST (+0.239), OREB (+0.209).
- **d128 mildly worse**: 11/12 targets degraded (only FGM improved); net +1.94%.
- Monotonic degradation with capacity: the signal-to-noise ratio in single-game stats cannot support more parameters — a larger model memorizes noise and generalizes worse.

### Conclusion

**Capacity is not a lever on the generalized path; keep d_model=64, num_layers=2.** The ceiling is data/task-bound, not architecture-bound. This also settles mixed precision (above): there is no larger model to accelerate, and scaling would hurt accuracy.

*Depth caveat*: this sweep varied width only (num_layers fixed at 2); depth was never varied on the generalized path. Given width degrades monotonically and the task is noise-bound, a deeper model would be expected to behave the same or worse — but that is inference, not measurement. The open question is whether the *full-roster* data volume (~6.4× windows) justifies more capacity; revisit after the data-scaling run.

## Principle

Storage precision and compute precision are **independent levers**. Shrink the payload with float16 *storage*; keep the training math in float32 until model size or hardware makes reduced-precision *compute* worthwhile. Quantize for transport, not for training.

## References

- Experiment: `hoops-experiments/dtype_sensitivity_worker.py`, `hoops-experiments/dtype_check.py`
- Baseline: 60p cohort, post-`train_torch` fair-eval fix (shuffle-before-split, held-out val, patience=10)
- Related: `docs/feature_architecture.md` (typed base + projections)
