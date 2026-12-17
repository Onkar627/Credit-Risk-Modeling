"""Checks on the exported models in models/. No loan-level data is needed."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from portable_model import load_spec, predict  # noqa: E402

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
    by_fico = [predict("independent", pd.DataFrame([{**loan, "fico_range_low": f}]))[0][0]
               for f in (660, 710, 760, 810)]
    assert all(a > b for a, b in zip(by_fico, by_fico[1:]))
    by_rate = [predict("enhanced", pd.DataFrame([{**loan, "int_rate": r}]))[0][0] for r in (7, 12, 18)]
    assert all(a < b for a, b in zip(by_rate, by_rate[1:]))
