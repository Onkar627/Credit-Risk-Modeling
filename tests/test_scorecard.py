"""Binning, weight of evidence, information value and points scaling."""

import numpy as np
import pandas as pd
import pytest

from credit_risk.scorecard import Characteristic, Scorecard, merge_bins, score_bands, woe_iv


def test_woe_is_zero_when_a_bin_mirrors_the_population():
    woe, iv = woe_iv(goods=[900, 450], bads=[100, 50])
    np.testing.assert_allclose(woe, 0, atol=5e-3)  # only the 0.5 count smoothing moves it
    assert iv.sum() == pytest.approx(0, abs=1e-5)


def test_woe_sign_and_value():
    # Bin 1 holds 80% of goods but 50% of bads: safer than average.
    woe, iv = woe_iv(goods=[8000, 2000], bads=[500, 500])
    assert woe[0] == pytest.approx(np.log(0.8 / 0.5), abs=1e-3)
    assert woe[1] < 0 < woe[0]
    assert iv.sum() > 0


def test_merged_bins_are_monotonic_large_and_few():
    counts = np.array([100, 80, 120, 10, 90, 110, 100, 95, 105, 100, 15])
    bads = np.array([5, 6, 4, 3, 12, 15, 14, 20, 22, 30, 1])
    assignment = merge_bins(counts, bads, direction=1, min_share=0.05, max_bins=5)
    merged_counts = np.bincount(assignment, weights=counts)
    rates = np.bincount(assignment, weights=bads) / merged_counts
    assert (np.diff(rates) >= 0).all()
    assert (merged_counts / counts.sum() >= 0.05).all()
    assert len(merged_counts) <= 5
    assert (np.diff(assignment) >= 0).all()  # neighbours only


def test_numeric_characteristic_orders_risk():
    rng = np.random.default_rng(0)
    fico = pd.Series(rng.integers(132, 170, 20_000) * 5, name="fico_range_low").astype(float)
    y = (rng.random(len(fico)) < 1 / (1 + np.exp(2 + (fico - 700) / 30))).astype(int)
    fico.iloc[:50] = np.nan
    c = Characteristic.fit(fico, y)
    table = c.table[~c.table["bin"].str.startswith("Missing")]
    assert table["bad_rate"].is_monotonic_decreasing
    assert len(c.labels) == len(c.woe) == len(c.edges) + 1
    assert c.transform(pd.Series([np.nan]))[0] == c.missing_woe
    assert c.transform(pd.Series([840.0]))[0] > c.transform(pd.Series([660.0]))[0]


def test_categorical_characteristic_handles_unseen_levels():
    rng = np.random.default_rng(1)
    purpose = pd.Series(rng.choice(["a", "b", "c", "d"], 5000), name="purpose")
    y = (rng.random(5000) < purpose.map({"a": 0.05, "b": 0.1, "c": 0.15, "d": 0.3})).astype(int)
    c = Characteristic.fit(purpose, y)
    assert c.transform(pd.Series(["new level"]))[0] == 0
    assert c.transform(pd.Series(["a"]))[0] > c.transform(pd.Series(["d"]))[0]


def test_points_scaling_follows_pdo_convention():
    card = Scorecard(pdo=20, base_score=600, base_odds=50)
    assert card.offset + card.factor * np.log(50) == pytest.approx(600)
    assert card.factor * np.log(100) - card.factor * np.log(50) == pytest.approx(20)


def test_fitted_scorecard(splits, tmp_path):
    card = Scorecard().fit(splits["train"])
    assert card.selected and all(b < 0 for b in card.coefficients.values())
    iv = card.information_value.set_index("variable")["iv"]
    assert (iv[card.selected] >= card.min_iv).all()

    test = splits["test"]
    safe = test.assign(fico_range_low=840, dti=2.0, inq_last_6mths=0)
    risky = test.assign(fico_range_low=660, dti=34.0, inq_last_6mths=5)
    assert (card.score(safe) >= card.score(risky)).all()
    assert ((card.probability(test) > 0) & (card.probability(test) < 1)).all()

    path = tmp_path / "scorecard.json"
    card.save(path)
    np.testing.assert_array_equal(Scorecard.load(path).score(test), card.score(test))


def test_score_bands_cover_every_loan(splits):
    card = Scorecard().fit(splits["train"])
    scored = splits["test"].assign(scorecard_points=card.score(splits["test"]))
    bands = score_bands(scored)
    assert bands["loans"].sum() == len(scored)
    assert bands["share"].iloc[[0, -1]].min() >= 0.03
    assert bands["cumulative_bad_share"].iloc[-1] == pytest.approx(1)
