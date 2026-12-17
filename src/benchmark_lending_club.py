import duckdb

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss
)


# 1. Retrieve LendingClub subgrades
con = duckdb.connect(
    "data/credit_risk.duckdb",
    read_only=True
)

df = con.execute("""
    SELECT
        id,
        YEAR(TRY_STRPTIME(issue_d, '%b-%Y')) AS issue_year,
        sub_grade,

        CASE
            WHEN loan_status = 'Fully Paid' THEN 0
            WHEN loan_status = 'Charged Off' THEN 1
        END AS default_flag

    FROM raw_loans

    WHERE TRIM(term) = '36 months'
        AND YEAR(TRY_STRPTIME(issue_d, '%b-%Y'))
            BETWEEN 2011 AND 2013
        AND loan_status IN ('Fully Paid', 'Charged Off')
""").df()

con.close()


# 2. Chronological split
train = df[df["issue_year"] <= 2012].copy()
validation = df[df["issue_year"] == 2013].copy()

assert len(train) == 57571
assert len(validation) == 100422
assert df["id"].is_unique


# 3. Estimate charge-off rate for each subgrade
subgrade_rates = train.groupby(
    "sub_grade"
)["default_flag"].mean()

print("Training charge-off rates by subgrade:")
print(subgrade_rates.round(4))


# 4. Assign benchmark probabilities
benchmark_probabilities = (
    validation["sub_grade"]
    .map(subgrade_rates)
    .fillna(train["default_flag"].mean())
)

y_val = validation["default_flag"]


# 5. Evaluate benchmark
print("\nLendingClub subgrade benchmark:")

print(
    "ROC-AUC:",
    round(roc_auc_score(
        y_val, benchmark_probabilities
    ), 4)
)

print(
    "Average precision:",
    round(average_precision_score(
        y_val, benchmark_probabilities
    ), 4)
)

print(
    "Brier score:",
    round(brier_score_loss(
        y_val, benchmark_probabilities
    ), 4)
)