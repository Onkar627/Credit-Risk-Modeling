"""Portable model files and the dashboard snapshot.

Trained pipelines are saved as joblib files, which stay out of Git because
pickles can run code when loaded and depend on library versions. This module
writes readable equivalents to models/:

    independent.json, independent_coefficients.csv   logistic regression
    enhanced.json, enhanced_xgboost.json              XGBoost recipe and trees
    scorecard.json                                    bins, WoE and points

Each recipe stores reference predictions from the original pipeline, and
tests/test_exported_models.py checks that the exports reproduce them.
"""

import json
import re

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from . import config
from .features import label
from .models import predict
from .portable import predict as portable_predict

# Fictional applications used only to check that exports match the pipelines.
REFERENCE_LOANS = [
    dict(
        loan_amnt=10000,
        annual_inc=58000,
        dti=15,
        fico_range_low=710,
        emp_length="5 years",
        home_ownership="RENT",
        purpose="credit_card",
        delinq_2yrs=0,
        inq_last_6mths=1,
        open_acc=10,
        total_acc=22,
        revol_bal=6000,
        revol_util=42,
        pub_rec=0,
        int_rate=12.69,
    ),
    dict(
        loan_amnt=25000,
        annual_inc=42000,
        dti=31,
        fico_range_low=665,
        emp_length="< 1 year",
        home_ownership="RENT",
        purpose="small_business",
        delinq_2yrs=2,
        inq_last_6mths=4,
        open_acc=14,
        total_acc=18,
        revol_bal=21000,
        revol_util=88,
        pub_rec=1,
        int_rate=21.5,
    ),
    dict(
        loan_amnt=6000,
        annual_inc=120000,
        dti=8,
        fico_range_low=790,
        emp_length="10+ years",
        home_ownership="MORTGAGE",
        purpose="home_improvement",
        delinq_2yrs=0,
        inq_last_6mths=0,
        open_acc=7,
        total_acc=35,
        revol_bal=3500,
        revol_util=12,
        pub_rec=0,
        int_rate=6.03,
    ),
    dict(
        loan_amnt=12000,
        annual_inc=None,
        dti=None,
        fico_range_low=700,
        emp_length=None,
        home_ownership="OTHER",
        purpose="wedding",
        delinq_2yrs=0,
        inq_last_6mths=2,
        open_acc=5,
        total_acc=9,
        revol_bal=None,
        revol_util=None,
        pub_rec=0,
        int_rate=14.3,
    ),
]


def clean_name(column, level=None):
    """Readable feature names that XGBoost accepts (no '<', '[' or ']')."""
    name = column if level is None else f"{column}={level}"
    return re.sub(r"\s+", "_", name.replace("<", "lt"))


def export_model(bundle, models_dir=None):
    """Write a bundle's scoring recipe as JSON and check it reproduces the pipeline."""
    models_dir = models_dir or config.MODELS_DIR
    name = bundle["name"]
    pipeline, calibrator = bundle["model"], bundle["calibrator"]
    pre, clf = pipeline.named_steps["preprocessor"], pipeline.named_steps["classifier"]
    num_step = pre.named_transformers_["num"]
    imputer = num_step.named_steps["imputer"] if isinstance(num_step, Pipeline) else num_step
    scaler = num_step.named_steps.get("scaler") if isinstance(num_step, Pipeline) else None
    onehot = pre.named_transformers_["cat"]

    numeric, categorical = bundle["numerical_features"], bundle["categorical_features"]
    categories = [[col, [str(v) for v in levels]] for col, levels in zip(categorical, onehot.categories_)]
    feature_names = [clean_name(c) for c in numeric] + [
        clean_name(col, level) for col, levels in categories for level in levels
    ]

    spec = {
        "model": name,
        "description": bundle.get("description", ""),
        "target": "Lifetime charge-off (1) vs fully paid (0), 36-month LendingClub loans",
        "training_data": "Loans issued 2011-2012; calibrator fitted on 2013; tested out of time on 2014",
        "numerical_features": list(numeric),
        "imputer_medians": imputer.statistics_.tolist(),
        "scaler": None
        if scaler is None
        else {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()},
        "categories": categories,
        "feature_names": feature_names,
        "calibrator": {
            "method": "Platt scaling on the log-odds",
            "intercept": float(calibrator.intercept_[0]),
            "slope": float(calibrator.coef_[0][0]),
        },
    }
    if clf.__class__.__name__ == "LogisticRegression":
        spec["classifier"] = {
            "type": "logistic_regression",
            "intercept": float(clf.intercept_[0]),
            "coefficients": clf.coef_[0].tolist(),
        }
        table = pd.DataFrame({"feature": feature_names, "coefficient": clf.coef_[0]})
        table["odds_ratio"] = np.exp(table["coefficient"])
        table["note"] = [
            "per 1 standard deviation" if i < len(numeric) else "category indicator"
            for i in range(len(table))
        ]
        table.reindex(table["coefficient"].abs().sort_values(ascending=False).index).to_csv(
            models_dir / f"{name}_coefficients.csv", index=False, float_format="%.5f"
        )
    else:
        booster = clf.get_booster()
        booster.feature_names = feature_names
        booster.save_model(models_dir / f"{name}_xgboost.json")
        booster.feature_names = None
        params = clf.get_params()
        spec["classifier"] = {
            "type": "xgboost",
            "trees_file": f"{name}_xgboost.json",
            **{
                k: params[k]
                for k in ("n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree")
            },
        }

    loans = pd.DataFrame(REFERENCE_LOANS)
    raw, calibrated = predict(bundle, loans)
    spec["reference"] = {
        "loans": REFERENCE_LOANS,
        "original_pd": raw.tolist(),
        "calibrated_pd": calibrated.tolist(),
    }
    (models_dir / f"{name}.json").write_text(json.dumps(spec, indent=2) + "\n")

    check_raw, check_cal = portable_predict(name, loans, models_dir)
    if not (np.allclose(check_raw, raw, atol=1e-6) and np.allclose(check_cal, calibrated, atol=1e-6)):
        raise RuntimeError(f"Portable export of {name} does not reproduce the pipeline")


def dashboard_snapshot(test_metrics, deciles, n, volume, charged, importance=None, strategy=None):
    """Aggregate, rounded results that the dashboard displays."""

    def model_entry(name):
        m = test_metrics[test_metrics["model"] == name].set_index("variant")
        d = deciles[name]
        rows = [
            [
                int(round(r.loan_volume)),
                round(100 * r.observed_rate, 2),
                round(100 * r.mean_pd, 2),
                round(100 * r.mean_pd_calibrated, 2),
                int(round(r.expected_loss)),
                int(round(r.expected_loss_calibrated)),
                int(r.loans),
            ]
            for r in d.itertuples()
        ]
        return {
            "model": name.capitalize(),
            "auc": round(m.loc["original", "roc_auc"], 4),
            "ks": round(m.loc["original", "ks"], 4),
            "gini": round(m.loc["original", "gini"], 4),
            "ap": round(m.loc["original", "average_precision"], 4),
            "brier": [round(m.loc[v, "brier_score"], 4) for v in ("original", "calibrated")],
            "pred": [round(m.loc[v, "mean_pd"], 4) for v in ("original", "calibrated")],
            "loss": [
                round(float(d["expected_loss"].sum()), 2),
                round(float(d["expected_loss_calibrated"].sum()), 2),
            ],
            "rows": rows,
        }

    bench = test_metrics[test_metrics["model"] == "benchmark"].iloc[0]
    snapshot = {
        "mode": "snapshot",
        "n": int(n),
        "volume": float(volume),
        "charged": int(charged),
        "models": [model_entry("enhanced"), model_entry("independent")],
        "benchmark": [
            round(float(bench[k]), 4)
            for k in ("roc_auc", "gini", "ks", "average_precision", "brier_score", "mean_pd")
        ],
    }
    if importance is not None:
        enhanced, independent = importance["enhanced"], importance["independent"].set_index("feature")
        snapshot["importance"] = [
            [
                label(f),
                round(float(v), 4),
                None if f not in independent.index else round(float(independent.loc[f, "importance"]), 4),
            ]
            for f, v in zip(enhanced["feature"], enhanced["importance"])
        ]
    if strategy is not None:
        # Columns: approval rate, approved bad rate, charge-offs avoided, good loans declined,
        # net return on principal, approved count, net cash in USD. Use the counts from
        # the ranking step directly, since JavaScript and Python round half loans differently.
        snapshot["strategy"] = {
            name: [
                [
                    round(r.approval_rate, 2),
                    round(r.approved_bad_rate, 8),
                    round(r.charge_offs_avoided, 8),
                    round(r.good_loans_declined, 8),
                    round(r.net_return_on_principal, 8),
                    int(r.approved_loans),
                    round(r.net_cash, 2),
                ]
                for r in strategy[strategy["model"] == name].itertuples()
            ]
            for name in ("independent", "scorecard", "benchmark")
        }
    return snapshot
