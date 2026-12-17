import duckdb
import pandas as pd
import joblib

from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

from final_models import ROOT, prepare_inputs


# 1. Load development data
con = duckdb.connect(
    str(ROOT / "data/credit_risk.duckdb"),
    read_only=True
)

query = (
    ROOT / "sql/enhanced_modeling_data.sql"
).read_text()

df = con.execute(query).df()

con.close()


# 2. Select validation population
df["issue_date"] = pd.to_datetime(df["issue_date"])

validation = df[
    df["issue_date"].dt.year == 2013
].sample(
    n=10000,
    random_state=42
)

y_val = validation["default_flag"]


# 3. Original borrower features
raw_features = [
    "loan_amnt",
    "annual_inc",
    "dti",
    "fico_range_low",
    "emp_length",
    "home_ownership",
    "purpose",
    "delinq_2yrs",
    "inq_last_6mths",
    "open_acc",
    "total_acc",
    "revol_bal",
    "revol_util",
    "pub_rec"
]


# 4. Explain both models
for name in ["independent", "enhanced"]:

    bundle = joblib.load(
        ROOT / "models" / f"{name}_calibrated.joblib"
    )

    model = bundle["model"]

    num_features = bundle["numerical_features"]

    features = raw_features.copy()

    if name == "enhanced":
        features.append("int_rate")

    X_val = validation[features].copy()


    # Recalculate engineered features after shuffling
    def auc_scorer(fitted_model, X, y):

        X_prepared = prepare_inputs(X, num_features)

        probabilities = fitted_model.predict_proba(
            X_prepared
        )[:, 1]

        return roc_auc_score(y, probabilities)


    # 5. Calculate permutation importance
    importance = permutation_importance(
        model,
        X_val,
        y_val,
        scoring=auc_scorer,
        n_repeats=5,
        random_state=42,
        n_jobs=1
    )


    # 6. Display feature importance
    importance_df = pd.DataFrame({

        "Feature": features,

        "Importance": importance.importances_mean,

        "Std": importance.importances_std

    }).sort_values(
        "Importance",
        ascending=False
    )

    print(f"\n{name.upper()} FEATURE IMPORTANCE")

    print(
        importance_df.round(4).to_string(index=False)
    )

    importance_df.to_csv(
        ROOT / "reports" / f"{name}_importance.csv",
        index=False
    )