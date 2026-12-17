"""Export the trained pipelines to portable, human-readable files.

Reads models/{independent,enhanced}_calibrated.joblib (written by
final_models.py, kept out of Git) and writes:

    models/independent.json               scoring recipe + coefficients
    models/independent_coefficients.csv   readable coefficient table
    models/enhanced.json                  scoring recipe
    models/enhanced_xgboost.json          XGBoost trees (native JSON format)

Each recipe stores reference predictions from the original pipeline, so
tests/test_exported_models.py can prove the export reproduces them.

    python src/export_models.py
"""
import json
import re
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from final_models import prepare_inputs
from portable_model import MODELS, _logit, predict

warnings.filterwarnings("ignore", category=UserWarning)

DESCRIPTIONS = {
    "independent": "Logistic regression on borrower and loan characteristics. "
                   "Excludes the assigned interest rate, so it can score an application before pricing.",
    "enhanced": "XGBoost classifier on the same inputs plus the assigned interest rate. "
                "Applies after pricing.",
}

# Fictional applications used only to check that exports match the pipelines.
REFERENCE_LOANS = [
    dict(loan_amnt=10000, annual_inc=58000, dti=15, fico_range_low=710, emp_length="5 years",
         home_ownership="RENT", purpose="credit_card", delinq_2yrs=0, inq_last_6mths=1,
         open_acc=10, total_acc=22, revol_bal=6000, revol_util=42, pub_rec=0, int_rate=12.69),
    dict(loan_amnt=25000, annual_inc=42000, dti=31, fico_range_low=665, emp_length="< 1 year",
         home_ownership="RENT", purpose="small_business", delinq_2yrs=2, inq_last_6mths=4,
         open_acc=14, total_acc=18, revol_bal=21000, revol_util=88, pub_rec=1, int_rate=21.5),
    dict(loan_amnt=6000, annual_inc=120000, dti=8, fico_range_low=790, emp_length="10+ years",
         home_ownership="MORTGAGE", purpose="home_improvement", delinq_2yrs=0, inq_last_6mths=0,
         open_acc=7, total_acc=35, revol_bal=3500, revol_util=12, pub_rec=0, int_rate=6.03),
    dict(loan_amnt=12000, annual_inc=None, dti=None, fico_range_low=700, emp_length=None,
         home_ownership="OTHER", purpose="wedding", delinq_2yrs=0, inq_last_6mths=2,
         open_acc=5, total_acc=9, revol_bal=None, revol_util=None, pub_rec=0, int_rate=14.3),
]


def clean_name(column, level=None):
    """Readable feature names that XGBoost accepts (no '<', '[' or ']')."""
    name = column if level is None else f"{column}={level}"
    return re.sub(r"\s+", "_", name.replace("<", "lt"))


def export(name):
    bundle = joblib.load(MODELS / f"{name}_calibrated.joblib")
    pipeline, calibrator = bundle["model"], bundle["calibrator"]
    pre, clf = pipeline.named_steps["preprocessor"], pipeline.named_steps["classifier"]
    num_step = pre.named_transformers_["num"]
    imputer = num_step.named_steps["imputer"] if isinstance(num_step, Pipeline) else num_step
    scaler = num_step.named_steps.get("scaler") if isinstance(num_step, Pipeline) else None
    onehot = pre.named_transformers_["cat"]

    numeric, categorical = bundle["numerical_features"], bundle["categorical_features"]
    categories = [[col, [str(v) for v in levels]] for col, levels in zip(categorical, onehot.categories_)]
    feature_names = [clean_name(c) for c in numeric] + [
        clean_name(col, level) for col, levels in categories for level in levels]

    spec = {
        "model": name,
        "description": DESCRIPTIONS[name],
        "target": "Lifetime charge-off (1) vs fully paid (0), 36-month LendingClub loans",
        "training_data": "Loans issued 2011-2012; calibrator fitted on 2013; tested out of time on 2014",
        "numerical_features": numeric,
        "imputer_medians": imputer.statistics_.tolist(),
        "scaler": None if scaler is None else {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()},
        "categories": categories,
        "feature_names": feature_names,
        "calibrator": {"method": "Platt scaling on the log-odds",
                       "intercept": float(calibrator.intercept_[0]),
                       "slope": float(calibrator.coef_[0][0])},
    }

    if name == "independent":
        spec["classifier"] = {"type": "logistic_regression",
                              "intercept": float(clf.intercept_[0]),
                              "coefficients": clf.coef_[0].tolist()}
        table = pd.DataFrame({"feature": feature_names, "coefficient": clf.coef_[0]})
        table["odds_ratio"] = np.exp(table["coefficient"])
        table["note"] = ["per 1 standard deviation" if i < len(numeric) else "category indicator"
                         for i in range(len(table))]
        table.reindex(table["coefficient"].abs().sort_values(ascending=False).index).to_csv(
            MODELS / f"{name}_coefficients.csv", index=False, float_format="%.5f")
    else:
        booster = clf.get_booster()
        booster.feature_names = feature_names
        booster.save_model(MODELS / "enhanced_xgboost.json")
        params = clf.get_params()
        spec["classifier"] = {"type": "xgboost", "trees_file": "enhanced_xgboost.json",
                              **{k: params[k] for k in ("n_estimators", "max_depth", "learning_rate",
                                                        "subsample", "colsample_bytree")}}

    loans = pd.DataFrame(REFERENCE_LOANS)
    raw = pipeline.predict_proba(prepare_inputs(loans, numeric))[:, 1]
    calibrated = calibrator.predict_proba(_logit(raw).reshape(-1, 1))[:, 1]
    spec["reference"] = {"loans": REFERENCE_LOANS,
                         "original_pd": raw.tolist(), "calibrated_pd": calibrated.tolist()}
    (MODELS / f"{name}.json").write_text(json.dumps(spec, indent=2) + "\n")

    # Check the export before anyone relies on it.
    check_raw, check_cal = predict(name, loans)
    assert np.allclose(check_raw, raw, atol=1e-6) and np.allclose(check_cal, calibrated, atol=1e-6)
    print(f"Exported {name}: {len(feature_names)} model inputs, reference predictions reproduced.")


if __name__ == "__main__":
    for model_name in ("independent", "enhanced"):
        export(model_name)
