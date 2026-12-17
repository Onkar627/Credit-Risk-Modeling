"""Model pipelines, probability calibration and saved model bundles."""

from dataclasses import dataclass

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from . import config
from .features import CATEGORICAL, FEATURE_SETS, model_inputs

XGB_PARAMS = {
    "objective": "binary:logistic",
    "n_estimators": 300,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "eval_metric": "logloss",
    "random_state": config.RANDOM_STATE,
    "n_jobs": 4,
}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    algorithm: str  # "logistic" or "xgboost"
    numeric: tuple
    max_depth: int = 2
    description: str = ""


FINAL_MODELS = {
    "independent": ModelSpec(
        "independent",
        "logistic",
        tuple(FEATURE_SETS["independent"]),
        description="Logistic regression on application data. Scores loans before pricing.",
    ),
    "enhanced": ModelSpec(
        "enhanced",
        "xgboost",
        tuple(FEATURE_SETS["enhanced"]),
        max_depth=2,
        description="XGBoost on application data plus the assigned interest rate.",
    ),
}


def build_pipeline(algorithm, numeric, categorical=CATEGORICAL, max_depth=2):
    """Imputation, scaling (linear model only), one-hot encoding and a classifier."""
    numeric, categorical = list(numeric), list(categorical)
    encoder = OneHotEncoder(handle_unknown="ignore")
    if algorithm == "logistic":
        numeric_steps = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        classifier = LogisticRegression(max_iter=1000)
        sparse_threshold = 0.3
    elif algorithm == "xgboost":
        numeric_steps = SimpleImputer(strategy="median")
        classifier = XGBClassifier(max_depth=max_depth, **XGB_PARAMS)
        sparse_threshold = 0.0
    else:
        raise ValueError(f"Unknown algorithm {algorithm!r}")
    preprocessor = ColumnTransformer(
        [("num", numeric_steps, numeric), ("cat", encoder, categorical)],
        sparse_threshold=sparse_threshold,
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_calibrator(raw_probabilities, y):
    """Platt scaling: a logistic regression on the log-odds of the original scores."""
    calibrator = LogisticRegression(alpha=1e-6, max_iter=1000)
    return calibrator.fit(logit(raw_probabilities).reshape(-1, 1), np.asarray(y))


def calibrate(calibrator, raw_probabilities):
    return calibrator.predict_proba(logit(raw_probabilities).reshape(-1, 1))[:, 1]


def train_model(spec, train, validation):
    """Fit on the training vintages and calibrate on the validation vintage."""
    model = build_pipeline(spec.algorithm, spec.numeric, max_depth=spec.max_depth)
    model.fit(model_inputs(train, spec.numeric), train["default_flag"])
    raw = model.predict_proba(model_inputs(validation, spec.numeric))[:, 1]
    calibrator = fit_calibrator(raw, validation["default_flag"])
    return {
        "name": spec.name,
        "description": spec.description,
        "model": model,
        "calibrator": calibrator,
        "numerical_features": list(spec.numeric),
        "categorical_features": list(CATEGORICAL),
    }


def predict(bundle, df):
    """Original and calibrated probabilities of charge-off."""
    X = model_inputs(df, bundle["numerical_features"], bundle["categorical_features"])
    raw = bundle["model"].predict_proba(X)[:, 1]
    return raw, calibrate(bundle["calibrator"], raw)


def bundle_path(name, models_dir=None):
    return (models_dir or config.MODELS_DIR) / f"{name}_calibrated.joblib"


def save_bundle(bundle, models_dir=None):
    path = bundle_path(bundle["name"], models_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def load_bundle(name, models_dir=None):
    """Load a bundle written by `save_bundle`. Only open model files you trained yourself."""
    path = bundle_path(name, models_dir)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run `credit-risk train` first.")
    bundle = joblib.load(path)
    bundle.setdefault("name", name)
    return bundle
