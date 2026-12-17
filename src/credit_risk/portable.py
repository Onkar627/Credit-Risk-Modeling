"""Score loans with the exported model files in models/, without loading pickles.

Each models/<name>.json holds the full scoring recipe: engineered features,
median imputation, standardisation, one-hot categories, the classifier and
the Platt calibrator. The logistic regression needs only NumPy; the XGBoost
model also reads its trees from models/enhanced_xgboost.json.

    from credit_risk.portable import predict
    original_pd, calibrated_pd = predict("independent", loans_df)
"""

import json

import numpy as np
import pandas as pd

from . import config
from .features import model_inputs


def load_spec(name, models_dir=None):
    return json.loads(((models_dir or config.MODELS_DIR) / f"{name}.json").read_text())


def design_matrix(df, spec):
    """Turn raw loan fields into the classifier's input columns."""
    categorical = [col for col, _ in spec["categories"]]
    X = model_inputs(pd.DataFrame(df), spec["numerical_features"], categorical)
    num = X[spec["numerical_features"]].to_numpy(dtype=float)
    medians = np.asarray(spec["imputer_medians"])
    num = np.where(np.isnan(num), medians, num)
    if spec["scaler"]:
        num = (num - np.asarray(spec["scaler"]["mean"])) / np.asarray(spec["scaler"]["scale"])
    # Unknown categories become all zeros, as with OneHotEncoder(handle_unknown="ignore").
    dummies = [
        (X[col].to_numpy()[:, None] == np.asarray(levels)[None, :]).astype(float)
        for col, levels in spec["categories"]
    ]
    return np.hstack([num, *dummies])


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def predict(name, df, models_dir=None):
    """Return (original, calibrated) probabilities of charge-off."""
    models_dir = models_dir or config.MODELS_DIR
    spec = load_spec(name, models_dir)
    Z = design_matrix(df, spec)
    clf = spec["classifier"]
    if clf["type"] == "logistic_regression":
        raw = 1 / (1 + np.exp(-(clf["intercept"] + Z @ np.asarray(clf["coefficients"]))))
    else:
        import xgboost as xgb

        booster = xgb.Booster()
        booster.load_model(models_dir / clf["trees_file"])
        raw = booster.predict(xgb.DMatrix(Z, feature_names=spec["feature_names"]))
    raw = np.asarray(raw, dtype=float)
    cal = spec["calibrator"]
    calibrated = 1 / (1 + np.exp(-(cal["intercept"] + cal["slope"] * _logit(raw))))
    return raw, calibrated
