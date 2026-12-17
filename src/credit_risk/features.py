"""Model inputs and feature engineering.

Only information known when a loan is approved and priced may enter a model.
Repayment and recovery fields live in a separate table, and `model_inputs`
refuses any column listed in OUTCOME_COLUMNS, so they cannot leak in.
"""

import numpy as np
import pandas as pd

# Fields from the loan application and credit report.
APPLICATION_FIELDS = [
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
    "pub_rec",
]

# Set by LendingClub's own pricing, after its credit decision.
PRICING_FIELDS = ["sub_grade", "int_rate"]

ENGINEERED = ["loan_to_income", "log_annual_inc", "log_revol_bal"]

NUMERIC = [
    "loan_amnt",
    "dti",
    "fico_range_low",
    "delinq_2yrs",
    "inq_last_6mths",
    "open_acc",
    "total_acc",
    "revol_util",
    "pub_rec",
    *ENGINEERED,
]
CATEGORICAL = ["emp_length", "home_ownership", "purpose"]

# Numeric inputs of each final model. Both also use the categorical fields.
FEATURE_SETS = {
    "independent": NUMERIC,  # before pricing: can score any application
    "enhanced": [*NUMERIC, "int_rate"],  # after pricing: also uses the assigned rate
}

# Known only after origination. Never valid as model inputs.
OUTCOME_COLUMNS = frozenset(
    {
        "default_flag",
        "loan_status",
        "funded_amnt",
        "total_pymnt",
        "total_rec_prncp",
        "total_rec_int",
        "total_rec_late_fee",
        "recoveries",
        "collection_recovery_fee",
        "last_pymnt_d",
        "last_pymnt_amnt",
        "out_prncp",
        "last_fico_range_low",
        "last_fico_range_high",
        "debt_settlement_flag",
    }
)

LABELS = {
    "loan_amnt": "Loan amount",
    "annual_inc": "Annual income",
    "dti": "Debt-to-income",
    "fico_range_low": "FICO (lower bound)",
    "emp_length": "Employment length",
    "home_ownership": "Home ownership",
    "purpose": "Loan purpose",
    "delinq_2yrs": "Delinquencies, 2 years",
    "inq_last_6mths": "Inquiries, last 6 months",
    "open_acc": "Open accounts",
    "total_acc": "Total accounts",
    "revol_bal": "Revolving balance",
    "revol_util": "Revolving utilization",
    "pub_rec": "Public records",
    "int_rate": "Interest rate",
    "sub_grade": "LendingClub sub-grade",
    "loan_to_income": "Loan-to-income",
    "log_annual_inc": "Annual income (log)",
    "log_revol_bal": "Revolving balance (log)",
}


def label(name):
    """Readable name for a model input."""
    return LABELS.get(name, name.replace("_", " ").capitalize())


def engineer_features(df):
    """Add ratios and log transforms. Zero or negative inputs give missing values."""
    out = df.copy()
    income = out["annual_inc"]
    out["loan_to_income"] = out["loan_amnt"] / income.where(income > 0)
    out["log_annual_inc"] = np.log1p(income.where(income >= 0))
    out["log_revol_bal"] = np.log1p(out["revol_bal"].where(out["revol_bal"] >= 0))
    return out


def model_inputs(df, numeric, categorical=CATEGORICAL):
    """Return the model's input columns, in order, from raw loan fields."""
    leaked = OUTCOME_COLUMNS.intersection([*numeric, *categorical])
    if leaked:
        raise ValueError(f"Outcome fields cannot be model inputs: {sorted(leaked)}")
    X = engineer_features(pd.DataFrame(df))
    X[categorical] = X[categorical].astype(object).where(X[categorical].notna(), "Missing")
    return X[[*numeric, *categorical]]
