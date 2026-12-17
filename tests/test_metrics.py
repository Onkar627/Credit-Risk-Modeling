"""Validation metrics against hand-checkable cases."""

import numpy as np
import pytest

from credit_risk.metrics import (
    calibration_slope,
    decile_table,
    gains_table,
    ks_statistic,
    performance,
    rank_performance,
)


def test_ks_of_perfect_and_uninformative_scores():
    y = np.array([0, 0, 0, 1, 1, 1])
    assert ks_statistic(y, [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]) == pytest.approx(1)
    assert ks_statistic(y, [0.5] * 6) == pytest.approx(0)


def test_ks_small_example():
    # Threshold between 0.3 and 0.6 flags 2 of 3 bads and 1 of 3 goods.
    assert ks_statistic([0, 1, 0, 1, 0, 1], [0.1, 0.2, 0.3, 0.6, 0.7, 0.9]) == pytest.approx(2 / 3 - 1 / 3)


def test_performance_relations():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.02, 0.5, 5000)
    y = (rng.random(5000) < p).astype(int)
    m = performance(y, p)
    assert m["gini"] == pytest.approx(2 * m["roc_auc"] - 1)
    assert m["brier_score"] == pytest.approx(np.mean((p - y) ** 2))
    assert m["mean_pd"] == pytest.approx(p.mean())
    assert rank_performance(y, p)["roc_auc"] == pytest.approx(m["roc_auc"])


def test_calibrated_probabilities_have_unit_slope():
    rng = np.random.default_rng(2)
    p = rng.uniform(0.02, 0.6, 200_000)
    y = (rng.random(len(p)) < p).astype(int)
    intercept, slope = calibration_slope(y, p)
    assert intercept == pytest.approx(0, abs=0.05)
    assert slope == pytest.approx(1, abs=0.05)


def test_gains_curve_ends_at_one_and_never_falls():
    rng = np.random.default_rng(3)
    p = rng.random(1000)
    y = (rng.random(1000) < p).astype(int)
    g = gains_table(y, p)
    assert g["bad_share"].iloc[-1] == pytest.approx(1)
    assert (np.diff(g["bad_share"]) >= 0).all()
    assert (g["bad_share"] >= g["good_share"] - 1e-9).all()


def test_decile_table_totals():
    rng = np.random.default_rng(4)
    p = rng.uniform(0.01, 0.4, 1000)
    y = (rng.random(1000) < p).astype(int)
    exposure = rng.uniform(1000, 30000, 1000)
    t = decile_table(y, p, p * 0.9, exposure, lgd=0.6)
    assert list(t["risk_decile"]) == list(range(1, 11))
    assert t["loans"].sum() == 1000 and t["charged_off"].sum() == y.sum()
    assert t["loan_volume"].sum() == pytest.approx(exposure.sum())
    assert t["expected_loss"].sum() == pytest.approx((p * 0.6 * exposure).sum())
    assert t["mean_pd"].is_monotonic_increasing
