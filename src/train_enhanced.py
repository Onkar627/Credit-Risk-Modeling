import duckdb
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss
)


# 1. Load enhanced data from DuckDB
con = duckdb.connect(
    "data/credit_risk.duckdb",
    read_only=True
)

query = Path(
    "sql/enhanced_modeling_data.sql"
).read_text()

df = con.execute(query).df()

con.close()


# 2. Validate the joined dataset
print("Enhanced dataset shape:", df.shape)

assert len(df) == 157993
assert df["id"].is_unique
assert df["sub_grade"].notna().all()
assert df["int_rate"].notna().all()


# 3. Feature engineering
df["loan_to_income"] = (
    df["loan_amnt"] /
    df["annual_inc"].where(df["annual_inc"] > 0)
)

df["log_annual_inc"] = np.log1p(
    df["annual_inc"].where(df["annual_inc"] >= 0)
)

df["log_revol_bal"] = np.log1p(
    df["revol_bal"].where(df["revol_bal"] >= 0)
)


# 4. Chronological split
df["issue_date"] = pd.to_datetime(df["issue_date"])

train = df[df["issue_date"].dt.year <= 2012].copy()

validation = df[df["issue_date"].dt.year == 2013].copy()

assert len(train) == 57571
assert len(validation) == 100422

y_train = train["default_flag"]
y_val = validation["default_flag"]


# 5. Base numerical and categorical features
base_num = [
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

base_cat = [
    "emp_length",
    "home_ownership",
    "purpose"
]


# 6. Define four model experiments
experiments = [
    ("Independent", [], []),

    ("Independent + Subgrade",
     [], ["sub_grade"]),

    ("Independent + Interest Rate",
     ["int_rate"], []),

    ("Independent + Both",
     ["int_rate"], ["sub_grade"])
]

results = []


# 7. Train and evaluate each experiment
for name, extra_num, extra_cat in experiments:

    num_features = base_num + extra_num
    cat_features = base_cat + extra_cat

    features = num_features + cat_features

    X_train = train[features].copy()
    X_val = validation[features].copy()

    X_train[cat_features] = (
        X_train[cat_features].fillna("Missing")
    )

    X_val[cat_features] = (
        X_val[cat_features].fillna("Missing")
    )


    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])


    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, num_features),

        ("cat", OneHotEncoder(
            handle_unknown="ignore"
        ), cat_features)
    ])


    model = Pipeline([
        ("preprocessor", preprocessor),

        ("classifier", LogisticRegression(
            max_iter=1000
        ))
    ])


    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)[:, 1]


    results.append({
        "Model": name,
        "ROC-AUC": roc_auc_score(y_val, probabilities),
        "Average Precision": average_precision_score(
            y_val, probabilities
        ),
        "Brier Score": brier_score_loss(
            y_val, probabilities
        )
    })


# 8. Display comparison
results_df = pd.DataFrame(results)

print("\nModel comparison:")
print(results_df.round(4).to_string(index=False))

from xgboost import XGBClassifier

xgb_results = []

feature_sets = [
    ("Independent", base_num),

    ("Enhanced",
     base_num + ["int_rate"])
]


# Test different feature sets
for feature_set, num_features in feature_sets:

    cat_features = base_cat

    features = num_features + cat_features

    X_train = train[features].copy()
    X_val = validation[features].copy()

    X_train[cat_features] = (
        X_train[cat_features].fillna("Missing")
    )

    X_val[cat_features] = (
        X_val[cat_features].fillna("Missing")
    )


    # Test different tree depths
    for depth in [2, 3, 4]:

        preprocessor = ColumnTransformer([

            ("num",
             SimpleImputer(strategy="median"),
             num_features),

            ("cat",
             OneHotEncoder(handle_unknown="ignore"),
             cat_features)

        ], sparse_threshold=0.0)


        xgb_model = Pipeline([

            ("preprocessor", preprocessor),

            ("classifier", XGBClassifier(
                objective="binary:logistic",
                n_estimators=300,
                max_depth=depth,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                random_state=42,
                n_jobs=4
            ))

        ])


        # Train
        xgb_model.fit(X_train, y_train)


        # Evaluate training and validation
        train_probs = xgb_model.predict_proba(
            X_train
        )[:, 1]

        val_probs = xgb_model.predict_proba(
            X_val
        )[:, 1]


        xgb_results.append({
            "Feature Set": feature_set,
            "Depth": depth,
            "Train AUC": roc_auc_score(
                y_train, train_probs
            ),
            "Validation AUC": roc_auc_score(
                y_val, val_probs
            ),
            "Average Precision": average_precision_score(
                y_val, val_probs
            ),
            "Brier Score": brier_score_loss(
                y_val, val_probs
            )
        })

        print(
            f"Completed: {feature_set}, depth={depth}"
        )


xgb_results_df = pd.DataFrame(xgb_results)

print("\nXGBoost tuning results:")

print(
    xgb_results_df.round(4).to_string(index=False)
)