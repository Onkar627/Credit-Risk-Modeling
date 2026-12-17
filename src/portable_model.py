"""Score loans with the exported model files in models/, without loading pickles.

Each models/<name>.json holds the full scoring recipe: engineered features,
median imputation, standardisation, one-hot categories, the classifier and
the Platt calibrator. The logistic regression needs only NumPy; the XGBoost
model also reads its trees from models/enhanced_xgboost.json.

    from portable_model import predict
    original_pd, calibrated_pd = predict("independent", loans_df)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from final_models import prepare_inputs

MODELS = Path(__file__).resolve().parents[1] / "models"


def load_spec(name):
    return json.loads((MODELS / f"{name}.json").read_text())


def design_matrix(df, spec):
    """Turn raw loan fields into the classifier's input columns."""
    X = prepare_inputs(pd.DataFrame(df), spec["numerical_features"])
    num = X[spec["numerical_features"]].to_numpy(dtype=float)
    medians = np.asarray(spec["imputer_medians"])
    num = np.where(np.isnan(num), medians, num)
    if spec["scaler"]:
        num = (num - np.asarray(spec["scaler"]["mean"])) / np.asarray(spec["scaler"]["scale"])
    # Unknown categories become all zeros, as with OneHotEncoder(handle_unknown="ignore").
    dummies = [(X[col].to_numpy()[:, None] == np.asarray(levels)[None, :]).astype(float)
               for col, levels in spec["categories"]]
    return np.hstack([num, *dummies])


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def predict(name, df):
    """Return (original, calibrated) probabilities of charge-off."""
    spec = load_spec(name)
    Z = design_matrix(df, spec)
    clf = spec["classifier"]
    if clf["type"] == "logistic_regression":
        raw = 1 / (1 + np.exp(-(clf["intercept"] + Z @ np.asarray(clf["coefficients"]))))
    else:
        import xgboost as xgb
        booster = xgb.Booster()
        booster.load_model(MODELS / clf["trees_file"])
        raw = booster.predict(xgb.DMatrix(Z, feature_names=spec["feature_names"]))
    cal = spec["calibrator"]
    calibrated = 1 / (1 + np.exp(-(cal["intercept"] + cal["slope"] * _logit(raw))))
    return np.asarray(raw, dtype=float), calibrated
