"""Model development: compare candidate models on the 2013 validation vintage.

Reproduces the experiments that led to the two final models: raw versus
engineered inputs, the value of pricing information, and XGBoost tree depth.
"""

import pandas as pd

from .evaluation import subgrade_benchmark
from .features import CATEGORICAL, FEATURE_SETS, NUMERIC, model_inputs
from .metrics import performance
from .models import build_pipeline

RAW_NUMERIC = [
    "loan_amnt",
    "annual_inc",
    "dti",
    "fico_range_low",
    "delinq_2yrs",
    "inq_last_6mths",
    "open_acc",
    "total_acc",
    "revol_bal",
    "revol_util",
    "pub_rec",
]

# (candidate, algorithm, numeric inputs, extra categorical inputs, uses pricing, depth)
CANDIDATES = [
    ("Logistic regression, raw inputs", "logistic", RAW_NUMERIC, [], False, None),
    ("Logistic regression, engineered inputs", "logistic", NUMERIC, [], False, None),
    ("Logistic regression + sub-grade", "logistic", NUMERIC, ["sub_grade"], True, None),
    ("Logistic regression + interest rate", "logistic", FEATURE_SETS["enhanced"], [], True, None),
    ("Logistic regression + both", "logistic", FEATURE_SETS["enhanced"], ["sub_grade"], True, None),
    *[(f"XGBoost depth {d}", "xgboost", NUMERIC, [], False, d) for d in (2, 3, 4)],
    *[
        (f"XGBoost depth {d} + interest rate", "xgboost", FEATURE_SETS["enhanced"], [], True, d)
        for d in (2, 3, 4)
    ],
]

SELECTED = {
    "Logistic regression, engineered inputs": "independent",
    "XGBoost depth 2 + interest rate": "enhanced",
}


def compare_candidates(train, validation):
    rows = []
    y_train, y_val = train["default_flag"], validation["default_flag"]
    for name, algorithm, numeric, extra_cat, pricing, depth in CANDIDATES:
        categorical = [*CATEGORICAL, *extra_cat]
        model = build_pipeline(algorithm, numeric, categorical, max_depth=depth or 2)
        model.fit(model_inputs(train, numeric, categorical), y_train)
        p_train = model.predict_proba(model_inputs(train, numeric, categorical))[:, 1]
        p_val = model.predict_proba(model_inputs(validation, numeric, categorical))[:, 1]
        val = performance(y_val, p_val)
        rows.append(
            {
                "candidate": name,
                "uses_pricing": pricing,
                "train_auc": performance(y_train, p_train)["roc_auc"],
                "validation_auc": val["roc_auc"],
                "validation_ks": val["ks"],
                "validation_average_precision": val["average_precision"],
                "validation_brier": val["brier_score"],
                "selected_as": SELECTED.get(name, ""),
            }
        )
    bench = performance(y_val, subgrade_benchmark(train, validation))
    rows.append(
        {
            "candidate": "LendingClub sub-grade benchmark",
            "uses_pricing": True,
            "train_auc": float("nan"),
            "validation_auc": bench["roc_auc"],
            "validation_ks": bench["ks"],
            "validation_average_precision": bench["average_precision"],
            "validation_brier": bench["brier_score"],
            "selected_as": "benchmark",
        }
    )
    table = pd.DataFrame(rows)
    table["overfit_gap"] = table["train_auc"] - table["validation_auc"]
    return table
