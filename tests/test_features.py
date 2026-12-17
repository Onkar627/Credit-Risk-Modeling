"""Feature engineering and the guard against outcome leakage."""

import numpy as np
import pandas as pd
import pytest

from credit_risk.features import (
    CATEGORICAL,
    FEATURE_SETS,
    OUTCOME_COLUMNS,
    PRICING_FIELDS,
    engineer_features,
    model_inputs,
)

LOAN = dict(
    loan_amnt=12000.0,
    annual_inc=60000.0,
    dti=18.0,
    fico_range_low=700,
    emp_length=None,
    home_ownership="RENT",
    purpose="credit_card",
    delinq_2yrs=0,
    inq_last_6mths=1,
    open_acc=8,
    total_acc=20,
    revol_bal=5000.0,
    revol_util=40.0,
    pub_rec=0,
    int_rate=11.0,
)


def test_engineered_features():
    out = engineer_features(pd.DataFrame([LOAN]))
    assert out["loan_to_income"].iloc[0] == pytest.approx(0.2)
    assert out["log_annual_inc"].iloc[0] == pytest.approx(np.log1p(60000))
    assert out["log_revol_bal"].iloc[0] == pytest.approx(np.log1p(5000))


def test_impossible_values_become_missing_not_infinite():
    out = engineer_features(pd.DataFrame([{**LOAN, "annual_inc": 0, "revol_bal": -5}]))
    assert np.isnan(out["loan_to_income"].iloc[0])
    assert out["log_annual_inc"].iloc[0] == 0
    assert np.isnan(out["log_revol_bal"].iloc[0])


def test_model_inputs_order_and_missing_categories():
    X = model_inputs(pd.DataFrame([LOAN]), FEATURE_SETS["enhanced"])
    assert list(X.columns) == [*FEATURE_SETS["enhanced"], *CATEGORICAL]
    assert X["emp_length"].iloc[0] == "Missing"


@pytest.mark.parametrize("column", sorted(OUTCOME_COLUMNS))
def test_outcome_fields_are_rejected(column):
    with pytest.raises(ValueError, match="Outcome fields"):
        model_inputs(pd.DataFrame([LOAN]), [column])


def test_feature_sets_contain_no_outcomes_and_independent_has_no_pricing():
    for numeric in FEATURE_SETS.values():
        assert not OUTCOME_COLUMNS & set(numeric)
    assert not set(PRICING_FIELDS) & set(FEATURE_SETS["independent"])
    assert "int_rate" in FEATURE_SETS["enhanced"]
