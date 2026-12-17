import duckdb
import pandas as pd
import joblib
import numpy as np

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    roc_curve
)

from final_models import (
    ROOT,
    prepare_inputs,
    probability_logit
)


# 1. Load final test population
con = duckdb.connect(
    str(ROOT / "data/credit_risk.duckdb"),
    read_only=True
)

query = (
    ROOT / "sql/final_test_data.sql"
).read_text()

test = con.execute(query).df()


# 2. Retrieve training subgrade statistics
benchmark_train = con.execute("""
    SELECT
        sub_grade,
        COUNT(*) AS total_loans,

        SUM(
            CASE
                WHEN loan_status = 'Charged Off' THEN 1
                ELSE 0
            END
        ) AS charged_off

    FROM raw_loans

    WHERE TRIM(term) = '36 months'
        AND YEAR(TRY_STRPTIME(issue_d, '%b-%Y'))
            BETWEEN 2011 AND 2012
        AND loan_status IN ('Fully Paid', 'Charged Off')

    GROUP BY sub_grade
""").df()

con.close()


# 3. Validate test data
assert len(test) == 162570
assert test["id"].is_unique

y_test = test["default_flag"]

print("Test observations:", len(test))
print(f"Actual charge-off rate: {y_test.mean():.4%}")


# 4. Evaluation metrics function
def evaluate(name, probabilities):

    auc = roc_auc_score(y_test, probabilities)

    fpr, tpr, thresholds = roc_curve(
        y_test, probabilities
    )

    return {
        "Model": name,

        "ROC-AUC": auc,

        "Gini": 2 * auc - 1,

        "KS": np.max(tpr - fpr),

        "Average Precision": average_precision_score(
            y_test, probabilities
        ),

        "Brier Score": brier_score_loss(
            y_test, probabilities
        ),

        "Predicted Rate": np.mean(probabilities)
    }


results = []


# 5. LendingClub benchmark
training_rate = (
    benchmark_train["charged_off"].sum() /
    benchmark_train["total_loans"].sum()
)

benchmark_train["default_rate"] = (
    benchmark_train["charged_off"] /
    benchmark_train["total_loans"]
)

subgrade_rates = benchmark_train.set_index(
    "sub_grade"
)["default_rate"]

benchmark_probs = (
    test["sub_grade"]
    .map(subgrade_rates)
    .fillna(training_rate)
)

results.append(
    evaluate("LendingClub Benchmark", benchmark_probs)
)


# 6. Load and evaluate saved models
for name in ["independent", "enhanced"]:

    bundle = joblib.load(
        ROOT / "models" / f"{name}_calibrated.joblib"
    )

    model = bundle["model"]
    calibrator = bundle["calibrator"]

    num_features = bundle["numerical_features"]

    X_test = prepare_inputs(test, num_features)


    # Original probabilities
    raw_probs = model.predict_proba(X_test)[:, 1]


    # Calibrated probabilities
    calibrated_probs = calibrator.predict_proba(
        probability_logit(raw_probs)
    )[:, 1]


    results.append(
        evaluate(f"{name} - original", raw_probs)
    )

    results.append(
        evaluate(f"{name} - calibrated", calibrated_probs)
    )


# 7. Display final performance
results_df = pd.DataFrame(results)

print("\nFINAL OUT-OF-TIME TEST RESULTS")
print("-" * 70)

print(results_df.round(4).to_string(index=False))


# 8. Save evaluation results
report_dir = ROOT / "reports"

report_dir.mkdir(exist_ok=True)

results_df.to_csv(
    report_dir / "final_test_metrics.csv",
    index=False
)

print("\nFinal test results saved successfully!")