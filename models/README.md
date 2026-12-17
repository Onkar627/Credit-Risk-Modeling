# Trained models

The two final probability of default (PD) models, exported as portable, readable files. They were trained on loans issued in 2011–2012, calibrated on 2013 and tested out of time on 2014. See the [main README](../README.md#key-results) for performance.

| File | Contents |
| --- | --- |
| [`independent.json`](independent.json) | Logistic regression scoring recipe: engineered features, median imputation, standardisation, one-hot categories, coefficients and calibrator |
| [`independent_coefficients.csv`](independent_coefficients.csv) | Coefficients and odds ratios, sorted by size |
| [`enhanced.json`](enhanced.json) | XGBoost scoring recipe: preprocessing, hyperparameters and calibrator |
| [`enhanced_xgboost.json`](enhanced_xgboost.json) | The 300 boosted trees (depth 2) in XGBoost's native JSON format |

## How a loan is scored

1. Engineer `loan_to_income`, `log_annual_inc` and `log_revol_bal` from the raw fields.
2. Fill missing numeric values with the 2011–2012 training medians. The logistic regression also standardises them.
3. One-hot encode employment length, home ownership and loan purpose. Unseen categories become all zeros.
4. Score with the classifier to get the original PD.
5. Calibrate with Platt scaling: `calibrated = sigmoid(a + b × logit(original))`, with `a` and `b` fitted on 2013 loans.

```python
import sys; sys.path.insert(0, "src")
import pandas as pd
from portable_model import predict

loan = pd.DataFrame([dict(
    loan_amnt=10000, annual_inc=58000, dti=15, fico_range_low=710, emp_length="5 years",
    home_ownership="RENT", purpose="credit_card", delinq_2yrs=0, inq_last_6mths=1,
    open_acc=10, total_acc=22, revol_bal=6000, revol_util=42, pub_rec=0, int_rate=12.69)])

original_pd, calibrated_pd = predict("enhanced", loan)   # about 9.4% and 8.2%
```

## Reading the logistic regression

Numeric coefficients are per one standard deviation. A one-SD higher FICO score multiplies the odds of charge-off by about 0.67. Recent credit inquiries, revolving utilisation, debt-to-income and loan-to-income raise risk, while higher income lowers it. Category indicators are measured against a baseline of zero, because the encoder keeps every level.

## Reproducing and integrity checks

`python src/final_models.py` trains the pipelines and saves them as `.joblib` files. These stay out of Git because pickles can run code when loaded and depend on library versions. `python src/export_models.py` then writes the files above. Each JSON stores reference predictions from the original pipeline, and [`tests/test_exported_models.py`](../tests/test_exported_models.py) checks in CI that the exports reproduce them exactly. The tests also check coefficient signs against credit intuition and that the independent model ignores the interest rate.
