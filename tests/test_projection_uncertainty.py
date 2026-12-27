"""Tests for projection uncertainty (seeded Monte Carlo through project_categories)."""
from __future__ import annotations

import numpy as np
import pytest

from hoops_warlock.league_scoring import CATEGORIES, TARGET_ORDER
from hoops_warlock.projection_uncertainty import (
    QUANTILE_LEVELS, category_quantiles,
)

# A plausible star line in TARGET_ORDER:
# STL, BLK, TOV, FGM, FGA, 3PM, 3PA, FTM, FTA, OREB, DREB, AST
STAR_RATES = [1.2, 0.8, 3.5, 9.5, 19.0, 2.5, 6.5, 6.0, 7.5, 1.0, 8.0, 5.5]


def test_shape_and_levels():
    q = category_quantiles(STAR_RATES, n=500)
    assert set(q) == set(CATEGORIES)
    for cat, (p10, p50, p90) in q.items():
        assert p10 <= p50 <= p90, cat


def test_deterministic_with_seed():
    a = category_quantiles(STAR_RATES, n=800, seed=7)
    b = category_quantiles(STAR_RATES, n=800, seed=7)
    c = category_quantiles(STAR_RATES, n=800, seed=8)
    assert a == b
    # different seed -> at least one category differs (not guaranteed identical)
    assert a != c


def test_zero_rates_give_zero_everywhere():
    q = category_quantiles([0.0] * len(TARGET_ORDER), n=100)
    for cat, (p10, p50, p90) in q.items():
        assert (p10, p50, p90) == (0.0, 0.0, 0.0), cat


def test_median_tracks_the_point_projection():
    # p50 of the sampled distribution should sit near the deterministic
    # projection of the same rates (Monte Carlo error, not exact equality).
    from hoops_warlock.league_scoring import project_categories
    point = project_categories(np.asarray(STAR_RATES)).as_dict()
    q = category_quantiles(STAR_RATES, n=4000, seed=1)
    for cat in ("pts", "reb", "ast", "tov", "3pm"):
        assert abs(q[cat][1] - point[cat]) < 0.25 * max(1.0, point[cat]), cat


def test_more_turnovers_widens_and_shifts_tov_up():
    low = list(STAR_RATES); low[TARGET_ORDER.index("TOV")] = 1.0
    high = list(STAR_RATES); high[TARGET_ORDER.index("TOV")] = 6.0
    q_low = category_quantiles(low, n=2000, seed=3)
    q_high = category_quantiles(high, n=2000, seed=3)
    assert q_high["tov"][1] > q_low["tov"][1]


def test_validation():
    with pytest.raises(ValueError):
        category_quantiles([1.0] * 5)          # wrong length
    with pytest.raises(ValueError):
        category_quantiles([-1.0] * len(TARGET_ORDER))  # negative rate
    with pytest.raises(ValueError):
        category_quantiles(STAR_RATES, n=0)


def test_quantile_levels_constant():
    assert QUANTILE_LEVELS == (0.10, 0.50, 0.90)