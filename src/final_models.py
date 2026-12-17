import duckdb
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss

from xgboost import XGBClassifier


# 1. Define project paths and features

ROOT = Path(__file__).resolve().parents[1]

BASE_NUM = [
    "loan_amnt",
    "dti",
    "fico_range_low",
    "delinq_2yrs",
    "inq_last_6mths",
    "open_acc",
    "total_acc",
    "revol_util",
    "pub_rec",
    "loan_to_income",
    "log_annual_inc",
    "log_revol_bal"
]

BASE_CAT = [
    "emp_length",
    "home_ownership",
    "purpose"
]


# 2. Reusable feature engineering function

def prepare_inputs(df, num_features):

    X = df.copy()

    X["loan_to_income"] = (
        X["loan_amnt"] /
        X["annual_inc"].where(X["annual_inc"] > 0)
    )

    X["log_annual_inc"] = np.log1p(
        X["annual_inc"].where(X["annual_inc"] >= 0)
    )

    X["log_revol_bal"] = np.log1p(
        X["revol_bal"].where(X["revol_bal"] >= 0)
    )

    X[BASE_CAT] = X[BASE_CAT].fillna("Missing")

    return X[num_features + BASE_CAT]


# 3. Convert probabilities into log-odds

def probability_logit(probabilities):

    p = np.clip(probabilities, 1e-6, 1 - 1e-6)

    return np.log(p / (1 - p)).reshape(-1, 1)


# 4. Build the selected model pipelines

def build_model(model_name, num_features):

    if model_name == "independent":

        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        classifier = LogisticRegression(max_iter=1000)

        sparse_threshold = 0.3

    else:

        numeric_pipeline = SimpleImputer(
            strategy="median"
        )

        classifier = XGBClassifier(
            objective="binary:logistic",
            n_estimators=300,
            max_depth=2,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
            n_jobs=4
        )

        sparse_threshold = 0.0

    preprocessor = ColumnTransformer([

        ("num", numeric_pipeline, num_features),

        ("cat", OneHotEncoder(
            handle_unknown="ignore"
        ), BASE_CAT)

    ], sparse_threshold=sparse_threshold)

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])


# 5. Main training and calibration process

def main():

    con = duckdb.connect(
        str(ROOT / "data/credit_risk.duckdb"),
        read_only=True
    )

    query = (
        ROOT / "sql/enhanced_modeling_data.sql"
    ).read_text()

    df = con.execute(query).df()

    con.close()

    assert len(df) == 157993
    assert df["id"].is_unique

    df["issue_date"] = pd.to_datetime(df["issue_date"])

    train = df[df["issue_date"].dt.year <= 2012].copy()

    validation = df[
        df["issue_date"].dt.year == 2013
    ].copy()

    assert len(train) == 57571
    assert len(validation) == 100422

    y_train = train["default_flag"]
    y_val = validation["default_flag"]


    # Selected model configurations

    configurations = [

        ("independent", BASE_NUM),

        ("enhanced", BASE_NUM + ["int_rate"])

    ]


    # Create model storage directory

    model_dir = ROOT / "models"

    model_dir.mkdir(exist_ok=True)


    for model_name, num_features in configurations:

        X_train = prepare_inputs(train, num_features)
        X_val = prepare_inputs(validation, num_features)


        # Train original model

        model = build_model(model_name, num_features)

        model.fit(X_train, y_train)

        raw_probs = model.predict_proba(X_val)[:, 1]


        # Fit probability calibrator

        calibrator = LogisticRegression(
            C=1e6,
            max_iter=1000
        )

        calibrator.fit(
            probability_logit(raw_probs),
            y_val
        )


        # Generate calibrated probabilities

        calibrated_probs = calibrator.predict_proba(
            probability_logit(raw_probs)
        )[:, 1]


        # Display results

        print(f"\n{model_name.upper()} MODEL")

        print("-" * 40)

        print(f"Actual rate: {y_val.mean():.4%}")

        print(
            f"Original predicted rate: "
            f"{raw_probs.mean():.4%}"
        )

        print(
            f"Calibrated predicted rate: "
            f"{calibrated_probs.mean():.4%}"
        )

        print(
            "Original Brier:",
            round(
                brier_score_loss(y_val, raw_probs), 6
            )
        )

        print(
            "Calibrated Brier:",
            round(
                brier_score_loss(
                    y_val, calibrated_probs
                ), 6
            )
        )

        print(
            "Original AUC:",
            round(roc_auc_score(y_val, raw_probs), 4)
        )

        print(
            "Calibrated AUC:",
            round(
                roc_auc_score(y_val, calibrated_probs),
                4
            )
        )

        print(
            "Calibration intercept:",
            calibrator.intercept_[0]
        )

        print(
            "Calibration slope:",
            calibrator.coef_[0][0]
        )


        # Save fitted model and calibrator

        bundle = {
            "model": model,
            "calibrator": calibrator,
            "numerical_features": num_features,
            "categorical_features": BASE_CAT
        }

        joblib.dump(
            bundle,
            model_dir / f"{model_name}_calibrated.joblib"
        )

        print("Model saved successfully!")


if __name__ == "__main__":
    main()