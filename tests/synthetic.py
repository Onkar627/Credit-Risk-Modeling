"""Synthetic LendingClub-style loans, so tests run without the real data."""

import duckdb
import numpy as np
import pandas as pd

STATUSES = ["Fully Paid", "Charged Off"]
PURPOSES = ["credit_card", "debt_consolidation", "home_improvement", "small_business", "car", "other"]
EMPLOYMENT = ["< 1 year", "1 year", "3 years", "5 years", "10+ years", None]


def synthetic_raw_loans(n=6000, seed=7):
    """Raw-format loans (every field text) with a known risk signal.

    Riskier borrowers have lower FICO scores, higher debt-to-income and more
    recent inquiries. Rows that the modeling table must exclude are appended.
    """
    rng = np.random.default_rng(seed)
    years = rng.choice([2011, 2012, 2013, 2014], size=n, p=[0.15, 0.2, 0.3, 0.35])
    months = rng.choice(["Jan", "Apr", "Jul", "Oct"], size=n)
    fico = rng.integers(132, 170, size=n) * 5
    dti = rng.uniform(0, 35, size=n).round(2)
    inquiries = rng.poisson(1, size=n)
    income = rng.lognormal(11, 0.5, size=n).round(-2)
    amount = rng.integers(10, 351, size=n) * 100
    rate = (26 - (fico - 660) / 9 + rng.normal(0, 1, n)).clip(5.5, 26).round(2)
    logit = -2.0 - (fico - 700) / 35 + (dti - 15) / 25 + 0.25 * inquiries + (amount / income) * 2
    default = rng.random(n) < 1 / (1 + np.exp(-logit))
    grade = np.clip(((rate - 5) / 3).astype(int), 0, 6)
    sub_grade = [f"{'ABCDEFG'[g]}{1 + i % 5}" for i, g in enumerate(grade)]
    repaid = np.where(default, amount * rng.uniform(0.2, 0.7, n), amount).round(2)
    interest = (amount * rate / 100 * np.where(default, 0.6, 1.4)).round(2)
    recoveries = np.where(default, (amount - repaid) * rng.uniform(0, 0.15, n), 0).round(2)
    df = pd.DataFrame(
        {
            "id": [str(100000 + i) for i in range(n)],
            "issue_d": [f"{m}-{y}" for m, y in zip(months, years)],
            "term": " 36 months",
            "loan_status": np.where(default, STATUSES[1], STATUSES[0]),
            "loan_amnt": amount,
            "funded_amnt": amount,
            "annual_inc": income,
            "dti": dti,
            "fico_range_low": fico,
            "emp_length": rng.choice(np.array(EMPLOYMENT, dtype=object), size=n),
            "home_ownership": rng.choice(["RENT", "MORTGAGE", "OWN"], size=n, p=[0.45, 0.45, 0.1]),
            "purpose": rng.choice(PURPOSES, size=n, p=[0.25, 0.45, 0.1, 0.05, 0.05, 0.1]),
            "delinq_2yrs": rng.poisson(0.2, size=n),
            "inq_last_6mths": inquiries,
            "open_acc": rng.integers(3, 25, size=n),
            "total_acc": rng.integers(25, 50, size=n),
            "revol_bal": rng.integers(0, 40000, size=n),
            "revol_util": rng.uniform(0, 100, size=n).round(1),
            "pub_rec": rng.poisson(0.1, size=n),
            "sub_grade": sub_grade,
            "int_rate": rate,
            "total_pymnt": (repaid + interest + recoveries).round(2),
            "total_rec_prncp": repaid,
            "total_rec_int": interest,
            "recoveries": recoveries,
            "collection_recovery_fee": (recoveries * 0.1).round(2),
        }
    )
    excluded = df.head(4).copy()
    excluded["id"] = ["x1", "x2", "x3", "x4"]
    excluded.loc[excluded.index[0], "term"] = " 60 months"
    excluded.loc[excluded.index[1], "issue_d"] = "Jan-2015"
    excluded.loc[excluded.index[2], "loan_status"] = "Current"
    excluded.loc[excluded.index[3], "issue_d"] = "Dec-2010"
    df = pd.concat([df, excluded], ignore_index=True)
    return df.astype(str).replace({"None": None, "nan": None})


def write_raw(database, raw):
    with duckdb.connect(str(database)) as con:
        con.register("raw", raw)
        con.execute("CREATE OR REPLACE TABLE raw_loans AS SELECT * FROM raw")
