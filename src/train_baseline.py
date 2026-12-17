import duckdb
import pandas as pd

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


# 1. Load data from DuckDB
con = duckdb.connect(
    "data/credit_risk.duckdb",
    read_only=True
)

df = con.execute("""
    SELECT *
    FROM modeling_loans
    WHERE issue_date < DATE '2014-01-01'
""").df()

con.close()


# 2. Chronological data split
df["issue_date"] = pd.to_datetime(df["issue_date"])

train = df[df["issue_date"].dt.year <= 2012].copy()

validation = df[df["issue_date"].dt.year == 2013].copy()

print("Training shape:", train.shape)
print("Validation shape:", validation.shape)


# 3. Define predictor variables
numerical_features = [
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
    "pub_rec"
]

categorical_features = [
    "emp_length",
    "home_ownership",
    "purpose"
]

features = numerical_features + categorical_features


# 4. Separate predictors and target
X_train = train[features].copy()
y_train = train["default_flag"]

X_val = validation[features].copy()
y_val = validation["default_flag"]

print("\nDataset dimensions:")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("X_val:", X_val.shape)
print("y_val:", y_val.shape)


# 5. Handle missing categorical values
X_train[categorical_features] = (
    X_train[categorical_features].fillna("Missing")
)

X_val[categorical_features] = (
    X_val[categorical_features].fillna("Missing")
)


# 6. Numerical preprocessing pipeline
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# 7. Combine preprocessing operations
preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numerical_features),

    ("cat", OneHotEncoder(
        handle_unknown="ignore"
    ), categorical_features)
])


# 8. Create logistic regression pipeline
model = Pipeline([
    ("preprocessor", preprocessor),

    ("classifier", LogisticRegression(
        max_iter=1000
    ))
])


# 9. Train the model
model.fit(X_train, y_train)

print("\nModel training complete!")

print(
    "Number of transformed features:",
    len(
        model.named_steps["preprocessor"]
        .get_feature_names_out()
    )
)


# 10. Generate validation probabilities
val_probabilities = model.predict_proba(X_val)[:, 1]


# 11. Evaluate model performance
roc_auc = roc_auc_score(y_val, val_probabilities)

avg_precision = average_precision_score(
    y_val, val_probabilities
)

brier = brier_score_loss(y_val, val_probabilities)


print("\nValidation results:")
print("-" * 40)

print(f"ROC-AUC:           {roc_auc:.4f}")
print(f"Average precision: {avg_precision:.4f}")
print(f"Brier score:       {brier:.4f}")

print(f"\nTraining charge-off rate: {y_train.mean():.2%}")
print(f"Validation charge-off rate: {y_val.mean():.2%}")

print("\nFirst 5 predicted probabilities:")
print(val_probabilities[:5])

# 12. Gini coefficient
gini = 2 * roc_auc - 1

print(f"\nGini coefficient: {gini:.4f}")


# 13. Risk decile analysis
risk_analysis = pd.DataFrame({
    "actual": y_val.to_numpy(),
    "predicted": val_probabilities
})

risk_analysis["risk_decile"] = pd.qcut(
    risk_analysis["predicted"],
    q=10,
    labels=False,
    duplicates="drop"
) + 1

decile_summary = risk_analysis.groupby(
    "risk_decile"
).agg(
    total_loans=("actual", "count"),
    charged_off=("actual", "sum"),
    predicted_rate=("predicted", "mean"),
    actual_rate=("actual", "mean")
)

print("\nRisk decile analysis:")
print(decile_summary.round(4))

import numpy as np
from sklearn.base import clone


# 14. Feature engineering function
def engineer_features(X):

    X = X.copy()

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

    return X


X_train_eng = engineer_features(X_train)
X_val_eng = engineer_features(X_val)


# 15. Define the new numerical predictors
engineered_numerical_features = [
    feature for feature in numerical_features
    if feature not in ["annual_inc", "revol_bal"]
] + [
    "loan_to_income",
    "log_annual_inc",
    "log_revol_bal"
]


# 16. New preprocessing pipeline
engineered_preprocessor = ColumnTransformer([
    ("num",
     clone(numeric_pipeline),
     engineered_numerical_features),

    ("cat",
     OneHotEncoder(handle_unknown="ignore"),
     categorical_features)
])


# 17. Train feature-engineered model
engineered_model = Pipeline([
    ("preprocessor", engineered_preprocessor),

    ("classifier", LogisticRegression(
        max_iter=1000
    ))
])

engineered_model.fit(X_train_eng, y_train)


# 18. Evaluate feature-engineered model
eng_probabilities = engineered_model.predict_proba(
    X_val_eng
)[:, 1]

print("\nFeature-engineered model results:")

print(
    "ROC-AUC:",
    round(roc_auc_score(y_val, eng_probabilities), 4)
)

print(
    "Average precision:",
    round(average_precision_score(
        y_val, eng_probabilities
    ), 4)
)

print(
    "Brier score:",
    round(brier_score_loss(
        y_val, eng_probabilities
    ), 4)
)

from xgboost import XGBClassifier


# 19. XGBoost preprocessing
xgb_preprocessor = ColumnTransformer([

    ("num",
     SimpleImputer(strategy="median"),
     engineered_numerical_features),

    ("cat",
     OneHotEncoder(handle_unknown="ignore"),
     categorical_features)

], sparse_threshold=0.0)


# 20. Build XGBoost pipeline
xgb_model = Pipeline([

    ("preprocessor", xgb_preprocessor),

    ("classifier", XGBClassifier(
        objective="binary:logistic",
        n_estimators=300,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
        n_jobs=4
    ))

])


# 21. Train XGBoost
xgb_model.fit(X_train_eng, y_train)


# 22. Generate validation probabilities
xgb_probabilities = xgb_model.predict_proba(
    X_val_eng
)[:, 1]


# 23. Evaluate XGBoost
print("\nXGBoost model results:")

print(
    "ROC-AUC:",
    round(roc_auc_score(y_val, xgb_probabilities), 4)
)

print(
    "Average precision:",
    round(average_precision_score(
        y_val, xgb_probabilities
    ), 4)
)

print(
    "Brier score:",
    round(brier_score_loss(
        y_val, xgb_probabilities
    ), 4)
)