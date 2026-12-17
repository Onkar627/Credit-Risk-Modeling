"""Benchmark, loss measurement and approval strategy."""

import numpy as np
import pandas as pd
import pytest

from credit_risk import evaluation

OUTCOMES = pd.DataFrame(
    {
        "id": ["a", "b", "c", "d"],
        "funded_amnt": [10_000.0, 10_000.0, 20_000.0, 5_000.0],
        "total_rec_prncp": [10_000.0, 4_000.0, 8_000.0, 5_000.0],
        "total_pymnt": [11_500.0, 5_200.0, 9_000.0, 5_600.0],
        "recoveries": [0.0, 1_000.0, 2_000.0, 0.0],
        "collection_recovery_fee": [0.0, 100.0, 0.0, 0.0],
    }
)
LOANS = pd.DataFrame(
    {
        "id": ["a", "b", "c", "d"],
        "default_flag": [0, 1, 1, 0],
        "issue_date": pd.to_datetime(["2014-01-01"] * 4),
    }
)


def test_realized_loss_is_exposure_less_net_recoveries():
    df = evaluation.with_outcomes(LOANS, OUTCOMES)
    # b: owed 6,000 at default, recovered 900 net; c: owed 12,000, recovered 2,000.
    np.testing.assert_allclose(df["realized_loss"], [0, 5_100, 10_000, 0])
    np.testing.assert_allclose(df["net_cash"], [1_500, -4_800, -11_000, 600])


def test_loss_parameters():
    params = evaluation.loss_parameters(LOANS, OUTCOMES)
    assert params["ead_share_of_principal"] == pytest.approx(18_000 / 30_000)
    assert params["lgd"] == pytest.approx(15_100 / 18_000)
    assert params["loss_share_of_principal"] == pytest.approx(15_100 / 30_000)


def test_subgrade_benchmark_uses_training_rates_and_falls_back_to_the_average():
    train = pd.DataFrame({"sub_grade": ["A1", "A1", "B1", "B1"], "default_flag": [0, 0, 1, 0]})
    target = pd.DataFrame({"sub_grade": ["A1", "B1", "G5"]})
    np.testing.assert_allclose(evaluation.subgrade_benchmark(train, target), [0.0, 0.5, 0.25])


def test_approval_strategy_with_a_perfect_ranking():
    rng = np.random.default_rng(0)
    n = 1000
    y = (rng.random(n) < 0.2).astype(int)
    ids = [str(i) for i in range(n)]
    scored = pd.DataFrame({"id": ids, "default_flag": y, "perfect_pd": y + rng.random(n) * 0.1})
    outcomes = pd.DataFrame(
        {
            "id": ids,
            "funded_amnt": 1000.0,
            "total_rec_prncp": np.where(y, 400.0, 1000.0),
            "total_pymnt": np.where(y, 500.0, 1150.0),
            "recoveries": 0.0,
            "collection_recovery_fee": 0.0,
        }
    )
    table = evaluation.approval_strategy(
        scored, outcomes, models=("perfect",), approval_rates=np.array([1 - y.mean(), 1.0])
    )
    declined_bads, everyone = table.iloc[0], table.iloc[1]
    assert everyone["approved_bad_rate"] == pytest.approx(y.mean())
    assert everyone["charge_offs_avoided"] == 0
    assert declined_bads["approved_bad_rate"] == pytest.approx(0)
    assert declined_bads["charge_offs_avoided"] == pytest.approx(1)
    assert declined_bads["net_return_on_principal"] == pytest.approx(0.15)
