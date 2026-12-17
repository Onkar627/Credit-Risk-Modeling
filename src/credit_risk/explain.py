"""Model explanations: permutation importance for both models, TreeSHAP for XGBoost."""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

from . import config
from .features import APPLICATION_FIELDS, model_inputs


def raw_fields(bundle):
    """Application fields a model reads, plus the interest rate if it uses pricing."""
    extra = ["int_rate"] if "int_rate" in bundle["numerical_features"] else []
    return [*APPLICATION_FIELDS, *extra]


def permutation_auc_importance(bundle, sample, n_repeats=5):
    """Mean drop in ROC-AUC when one raw field is shuffled.

    Engineered features are rebuilt after each shuffle, so shuffling income also
    moves loan-to-income and log income, as it would in reality.
    """
    fields = raw_fields(bundle)

    def auc(model, X, y):
        inputs = model_inputs(X, bundle["numerical_features"], bundle["categorical_features"])
        return roc_auc_score(y, model.predict_proba(inputs)[:, 1])

    result = permutation_importance(
        bundle["model"],
        sample[fields],
        sample["default_flag"],
        scoring=auc,
        n_repeats=n_repeats,
        random_state=config.RANDOM_STATE,
        n_jobs=1,
    )
    return pd.DataFrame(
        {
            "feature": fields,
            "importance": result.importances_mean,
            "std": result.importances_std,
        }
    ).sort_values("importance", ascending=False, ignore_index=True)


def tree_shap(bundle, sample):
    """Exact TreeSHAP contributions (log-odds) from XGBoost, one column per model input.

    One-hot columns are summed back to their categorical field, which keeps the
    explanation additive: base value + contributions = model log-odds.
    """
    pipeline = bundle["model"]
    preprocessor = pipeline.named_steps["preprocessor"]
    numeric, categorical = bundle["numerical_features"], bundle["categorical_features"]
    matrix = preprocessor.transform(model_inputs(sample, numeric, categorical))
    booster = pipeline.named_steps["classifier"].get_booster()
    contributions = booster.predict(xgb.DMatrix(np.asarray(matrix, dtype=float)), pred_contribs=True)
    encoder = preprocessor.named_transformers_["cat"]
    sources = list(numeric) + [c for c, levels in zip(categorical, encoder.categories_) for _ in levels]
    values = pd.DataFrame(contributions[:, :-1], columns=sources, index=sample.index)
    values = values.T.groupby(level=0, sort=False).sum().T
    return values, float(contributions[0, -1])


def shap_summary(values):
    """Mean absolute SHAP value per input, the usual global importance measure."""
    return (
        values.abs()
        .mean()
        .rename("mean_abs_shap")
        .sort_values(ascending=False)
        .rename_axis("feature")
        .reset_index()
    )
