"""Per-category projection uncertainty from the Poisson log-link.

The generalized model's raw outputs are Poisson rates (``exp`` of the log
link): for a Poisson, variance == mean, so every count channel carries its
own uncertainty for free. :func:`category_quantiles` turns one player's
12-channel rate vector (``TARGET_ORDER``) into per-category quantiles
(p10/p50/p90) by seeded Monte Carlo **through the same
:func:`~hoops_warlock.league_scoring.project_categories` mapping used for
point projections** -- ratios (fg_pct), weighted sums (pts = 2*fgm + 3pm +
ftm) and the td threshold are handled exactly as the engine handles them,
with no second scoring path.

Why Monte Carlo instead of closed form: the clean categories (single-channel
counts, ``reb`` as a Poisson sum) do have exact Poisson quantiles, but
``pts`` is a weighted sum, ``fg_pct``/``ft_pct`` are ratios of correlated
counts and ``td`` is a joint-event threshold -- analytic variance there buys
false precision. One seeded sampler keeps every category on the engine's own
semantics. Projections are directional (R^2 ~0.3): treat these bands as
ranking spread, not calibrated intervals.

Deterministic: same ``rates`` + ``seed`` -> identical quantiles.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .league_scoring import CATEGORIES, TARGET_ORDER, project_categories

# Quantile levels emitted per category (p10 / median / p90).
QUANTILE_LEVELS = (0.10, 0.50, 0.90)

# Default sample count: enough for stable p90 at n ~ thousands, fast enough
# to run per player inside a weekly projection pass.
DEFAULT_N = 4000


def category_quantiles(
    rates: Sequence[float],
    *,
    n: int = DEFAULT_N,
    seed: int = 0,
) -> dict[str, tuple[float, float, float]]:
    """Per-category (p10, p50, p90) for one player-game's Poisson rate vector.

    ``rates`` is the 12-channel vector in :data:`TARGET_ORDER` order -- i.e.
    ``np.exp(raw_model_output)``, the same scale :func:`project_categories`
    consumes. Each channel is drawn as Poisson(rate) (variance == mean, the
    "free" variance of the log-link), mapped through ``project_categories``,
    and quantiled per league category.
    """
    r = np.asarray(rates, dtype=np.float64)
    if r.shape != (len(TARGET_ORDER),):
        raise ValueError(
            f"expected {len(TARGET_ORDER)} rates in TARGET_ORDER, got shape {r.shape}")
    if np.any(r < 0):
        raise ValueError("Poisson rates must be >= 0")
    if n < 1:
        raise ValueError("n must be >= 1")

    rng = np.random.default_rng(seed)
    samples = rng.poisson(r, size=(n, len(TARGET_ORDER)))

    draws: dict[str, list[float]] = {c: [] for c in CATEGORIES}
    for s in samples:
        d = project_categories(s).as_dict()
        for c in CATEGORIES:
            draws[c].append(d[c])

    return {
        c: (float(np.quantile(draws[c], QUANTILE_LEVELS[0])),
            float(np.quantile(draws[c], QUANTILE_LEVELS[1])),
            float(np.quantile(draws[c], QUANTILE_LEVELS[2])))
        for c in CATEGORIES
    }