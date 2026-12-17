# Trained models

The final models, exported as portable, readable files by `credit-risk train` and `credit-risk scorecard`. They were trained on loans issued in 2011–2012, calibrated on 2013 and tested out of time on 2014. Performance is in the [main README](../README.md#results) and the [model card](../docs/model_card.md).

| File | Contents |
| --- | --- |
| [`independent.json`](independent.json) | Logistic regression scoring recipe: engineered features, median imputation, standardization, one-hot categories, coefficients and Platt calibrator |
| [`independent_coefficients.csv`](independent_coefficients.csv) | Coefficients and odds ratios, largest first |
| [`enhanced.json`](enhanced.json) | XGBoost scoring recipe: preprocessing, hyperparameters and calibrator |
| [`enhanced_xgboost.json`](enhanced_xgboost.json) | The 300 boosted trees (depth 2) in XGBoost's native JSON format |
| [`scorecard.json`](scorecard.json) | Points scorecard: bin edges and groups, WoE, coefficients and scaling for each characteristic |

## How a loan is scored

1. Engineer `loan_to_income`, `log_annual_inc` and `log_revol_bal` from the raw fields.
2. Fill missing numeric values with the 2011–2012 training medians. The logistic regression also standardizes them.
3. One-hot encode employment length, home ownership and loan purpose. Categories not seen in training become all zeros.
4. Score with the classifier to get the original PD.
5. Calibrate with Platt scaling: `calibrated = sigmoid(a + b × logit(original))`, with `a` and `b` fitted on 2013 loans.

```python
import pandas as pd

from credit_risk import config
from credit_risk.portable import predict
from credit_risk.scorecard import Scorecard

loan = pd.DataFrame([dict(
    loan_amnt=10000, annual_inc=58000, dti=15, fico_range_low=710, emp_length="5 years",
    home_ownership="RENT", purpose="credit_card", delinq_2yrs=0, inq_last_6mths=1,
    open_acc=10, total_acc=22, revol_bal=6000, revol_util=42, pub_rec=0, int_rate=12.69)])

original_pd, calibrated_pd = predict("enhanced", loan)  # about 9.2% and 8.1%
points = Scorecard.load(config.MODELS_DIR / "scorecard.json").score(loan)
```

## Reading the logistic regression

Numeric coefficients are per standard deviation. One standard deviation more FICO multiplies the odds of charge-off by about 0.67. Recent credit inquiries, revolving utilization, debt-to-income and loan-to-income raise risk; higher income lowers it. Category indicators are measured against a baseline of zero, because the encoder keeps every level.

## Why JSON instead of pickles

The pipeline also saves `*_calibrated.joblib` bundles for the local FastAPI app. They stay out of Git because pickles can run code when loaded and depend on library versions. Each JSON file stores reference predictions from the original pipeline, and [`tests/test_exported_models.py`](../tests/test_exported_models.py) checks in CI that the exports reproduce them. The tests also check coefficient signs against credit intuition and that the independent model ignores the interest rate.
