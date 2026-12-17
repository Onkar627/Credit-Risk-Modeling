import duckdb
import pandas as pd
import joblib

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

con.close()


# 2. Define illustrative LGD assumption
LGD = 0.60


# 3. Load both selected models
for name in ["independent", "enhanced"]:

    bundle = joblib.load(
        ROOT / "models" / f"{name}_calibrated.joblib"
    )

    model = bundle["model"]
    calibrator = bundle["calibrator"]

    X_test = prepare_inputs(
        test,
        bundle["numerical_features"]
    )


    # 4. Predict charge-off probabilities
    raw_probs = model.predict_proba(X_test)[:, 1]

    calibrated_probs = calibrator.predict_proba(
        probability_logit(raw_probs)
    )[:, 1]


    # 5. Construct portfolio dataset
    portfolio = pd.DataFrame({

        "loan_amount": test["loan_amnt"].to_numpy(),

        "actual": test["default_flag"].to_numpy(),

        "original_pd": raw_probs,

        "calibrated_pd": calibrated_probs

    })


    # 6. Calculate illustrative scenario losses
    portfolio["scenario_loss_original"] = (
        portfolio["original_pd"]
        * LGD
        * portfolio["loan_amount"]
    )

    portfolio["scenario_loss_calibrated"] = (
        portfolio["calibrated_pd"]
        * LGD
        * portfolio["loan_amount"]
    )


    # 7. Divide portfolio into risk deciles
    portfolio["risk_decile"] = pd.qcut(
        portfolio["original_pd"],
        q=10,
        labels=False,
        duplicates="drop"
    ) + 1


    # 8. Summarize each risk segment
    summary = portfolio.groupby(
        "risk_decile"
    ).agg(

        total_loans=("actual", "count"),

        loan_volume=("loan_amount", "sum"),

        actual_rate=("actual", "mean"),

        original_pd=("original_pd", "mean"),

        calibrated_pd=("calibrated_pd", "mean"),

        scenario_loss_original=(
            "scenario_loss_original", "sum"
        ),

        scenario_loss_calibrated=(
            "scenario_loss_calibrated", "sum"
        )

    )

    print(f"\n{name.upper()} PORTFOLIO ANALYSIS")

    print(summary.round(4).to_string())


    # 9. Portfolio totals
    total_volume = portfolio["loan_amount"].sum()

    original_loss = (
        portfolio["scenario_loss_original"].sum()
    )

    calibrated_loss = (
        portfolio["scenario_loss_calibrated"].sum()
    )

    print(
        f"\nTotal loan volume: ${total_volume:,.2f}"
    )

    print(
        f"Original probability loss scenario: "
        f"${original_loss:,.2f}"
    )

    print(
        f"Calibrated probability loss scenario: "
        f"${calibrated_loss:,.2f}"
    )


    # 10. Save portfolio report
    summary.to_csv(
        ROOT / "reports" / f"{name}_portfolio_risk.csv"
    )