"""Checks on the published model files in models/. No loan-level data is needed."""

import numpy as np
import pandas as pd
import pytest

from credit_risk import config
from credit_risk.portable import load_spec, predict
from credit_risk.scorecard import Scorecard

MODELS = ("independent", "enhanced")


@pytest.mark.parametrize("name", MODELS)
def test_export_reproduces_original_pipeline(name):
    ref = load_spec(name)["reference"]
    original, calibrated = predict(name, pd.DataFrame(ref["loans"]))
    np.testing.assert_allclose(original, ref["original_pd"], atol=1e-6)
    np.testing.assert_allclose(calibrated, ref["calibrated_pd"], atol=1e-6)


@pytest.mark.parametrize("name", MODELS)
def test_probabilities_are_valid_and_calibration_preserves_order(name):
    loans = pd.DataFrame(load_spec(name)["reference"]["loans"])
    original, calibrated = predict(name, loans)
    assert np.all((original > 0) & (original < 1))
    assert np.all((calibrated > 0) & (calibrated < 1))
    assert (np.argsort(original) == np.argsort(calibrated)).all()
    assert load_spec(name)["calibrator"]["slope"] > 0


def test_logistic_regression_signs_match_credit_intuition():
    spec = load_spec("independent")
    coef = dict(zip(spec["feature_names"], spec["classifier"]["coefficients"]))
    for riskier in ("dti", "inq_last_6mths", "revol_util", "loan_to_income"):
        assert coef[riskier] > 0, riskier
    for safer in ("fico_range_low", "log_annual_inc"):
        assert coef[safer] < 0, safer


def test_independent_model_ignores_interest_rate():
    loan = load_spec("independent")["reference"]["loans"][0]
    low, high = pd.DataFrame([{**loan, "int_rate": 6}]), pd.DataFrame([{**loan, "int_rate": 24}])
    assert predict("independent", low)[0][0] == pytest.approx(predict("independent", high)[0][0])


def test_risk_rises_with_lower_fico_and_higher_rate():
    loan = load_spec("independent")["reference"]["loans"][0]
    by_fico = [
        predict("independent", pd.DataFrame([{**loan, "fico_range_low": f}]))[0][0]
        for f in (660, 710, 760, 810)
    ]
    assert all(a > b for a, b in zip(by_fico, by_fico[1:]))
    by_rate = [predict("enhanced", pd.DataFrame([{**loan, "int_rate": r}]))[0][0] for r in (7, 12, 18)]
    assert all(a < b for a, b in zip(by_rate, by_rate[1:]))


def test_published_scorecard_scores_reference_loans():
    card = Scorecard.load(config.MODELS_DIR / "scorecard.json")
    loans = pd.DataFrame(load_spec("independent")["reference"]["loans"])
    points = card.score(loans)
    assert points[2] > points[0] > points[1]  # strong, average and weak applicants
    np.testing.assert_allclose(
        card.probability(loans), 1 / (1 + np.exp((points - card.offset) / card.factor))
    )
